"""Small persistent shared workspace; device views never move another device."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid


class WorkspaceConflict(ValueError):
    pass


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class WorkspaceStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / '.tasks/webui_workspace.json'
        self.changed = threading.Condition(threading.RLock())
        self._last_save = {}
        self._job_versions = {}
        self.data = dict(schema_version=2, revision=0, active_job_id=None,
                         last_completed_job_id=None, recent_job_summaries=[],
                         draft_form={}, editor_by_job={}, views_by_client={})
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding='utf-8'))
                if saved.get('schema_version') == 2:
                    self.data.update(saved)
            except (OSError, ValueError):
                # Leave a damaged file available for diagnosis instead of deleting it.
                pass

    @staticmethod
    def client_id(value):
        value = str(value or 'default')
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', value):
            raise ValueError('设备标识无效。')
        return value

    def _persist(self, notify=True):
        if notify:
            self.data['revision'] += 1
        atomic_json(self.path, self.data)
        if notify:
            self.changed.notify_all()

    def snapshot(self, client_id='default'):
        client_id = self.client_id(client_id)
        with self.changed:
            result = deepcopy(self.data)
            result['view'] = result.pop('views_by_client', {}).get(client_id, {})
            return result

    def save_view(self, client_id, view):
        client_id = self.client_id(client_id)
        if not isinstance(view, dict) or len(json.dumps(view)) > 24000:
            raise ValueError('查看状态无效或过大。')
        with self.changed:
            views = self.data['views_by_client']
            views.pop(client_id, None)
            views[client_id] = deepcopy(view)
            while len(views) > 64:
                views.pop(next(iter(views)))
            self._persist(notify=False)

    def save_draft(self, form):
        if not isinstance(form, dict) or len(json.dumps(form)) > 24000:
            raise ValueError('表单状态无效。')
        with self.changed:
            if self.data['draft_form'] == form:
                return
            self.data['draft_form'] = deepcopy(form)
            self._persist()

    def save_editor(self, job_id, regions, pending_start, expected_revision):
        with self.changed:
            current = self.data['editor_by_job'].get(job_id, {'revision': 0})
            if expected_revision is not None and int(expected_revision) != current['revision']:
                raise WorkspaceConflict('选区已在另一设备更新，请重新载入。')
            editor = dict(regions=regions, pendingStart=pending_start,
                          revision=current['revision'] + 1)
            self.data['editor_by_job'][job_id] = editor
            self._persist()
            return deepcopy(editor)

    def save_job(self, job_id, record, force=False):
        if not re.fullmatch(r'[0-9a-f]{32}', job_id):
            return
        with self.changed:
            version = int(record.get('progress_version', 0))
            if version < self._job_versions.get(job_id, -1):
                return
            summaries = self.data['recent_job_summaries']
            previous = next((s for s in summaries if s['job_id'] == job_id), None)
            status_changed = not previous or previous['status'] != record['status']
            now = time.monotonic()
            if not force and not status_changed and now - self._last_save.get(job_id, 0) < 1:
                return
            self._last_save[job_id] = now
            self._job_versions[job_id] = version
            atomic_json(self.root / 'outputs/fills' / job_id / 'job.json', record)
            summary = dict(job_id=job_id, status=record['status'],
                           parent_job_id=record.get('params', {}).get('parent_job_id'),
                           seed=record.get('params', {}).get('seed'),
                           finished=record.get('finished'), started=record.get('started'))
            self.data['recent_job_summaries'] = [summary] + [s for s in summaries if s['job_id'] != job_id][:39]
            if status_changed:
                if record['status'] in ('queued', 'running', 'finalizing'):
                    self.data['active_job_id'] = job_id
                elif self.data['active_job_id'] == job_id:
                    self.data['active_job_id'] = None
                if record['status'] in ('done', 'done_empty') and record.get('filled_path'):
                    current = next((s for s in summaries if s['job_id'] == self.data['last_completed_job_id']), None)
                    if (current is None or (record.get('finished') or record.get('started') or 0)
                            >= (current.get('finished') or current.get('started') or 0)):
                        self.data['last_completed_job_id'] = job_id
                self._persist()

    def load_jobs(self):
        records = {}
        for path in (self.root / 'outputs/fills').glob('*/job.json'):
            job_id = path.parent.name
            if not re.fullmatch(r'[0-9a-f]{32}', job_id):
                continue
            try:
                record = json.loads(path.read_text(encoding='utf-8'))
                for key in ('filled_path', 'mcz_path', 'osz_path'):
                    if record.get(key) and not Path(record[key]).resolve().is_relative_to(self.root / 'outputs/fills'):
                        raise ValueError('Output path escaped the job directory root')
                if record.get('status') in ('queued', 'running', 'cancelling', 'finalizing'):
                    record.update(status='error', error='服务重启中断了此任务；未自动重新生成。')
                records[job_id] = record
            except (OSError, ValueError, TypeError):
                continue
        return records
