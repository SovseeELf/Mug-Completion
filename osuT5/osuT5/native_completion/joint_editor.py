"""Four source-copy probabilities and one categorical distribution over a full mania row."""
import numpy as np
from scipy.special import logsumexp
import torch
from torch import nn
from torch.nn import functional as F

from conditioning_prep.instruction_score import EMPTY,TAP,HEAD,TAIL
from .instruction_editor import InstructionScoreHead,TextPositionReader


PLACE = np.array([1,4,16,64],np.int64)
BITS = np.array([1,2,4,8],np.int64)
SYMBOLS = (np.arange(256)[:,None]//PLACE)%4
FORMAT = 'p6_joint_instruction_rows_v1'


class JointInstructionHead(InstructionScoreHead):
    def __init__(self,width=64):
        super().__init__(width)
        self.row_residual=nn.Sequential(nn.Linear(width*3,width),nn.GELU(),nn.Linear(width,4+256+16))
        nn.init.zeros_(self.row_residual[-1].weight)
        nn.init.zeros_(self.row_residual[-1].bias)
        symbols=torch.from_numpy(SYMBOLS)
        self.register_buffer('row_basis',F.one_hot(symbols,4).reshape(256,16).float(),persistent=False)
        self.register_buffer('places',torch.from_numpy(PLACE),persistent=False)
        changes=((symbols[:,None]!=symbols[None])*torch.from_numpy(BITS)).sum(-1)
        self.register_buffer('changed_lanes',changes,persistent=False)

    @classmethod
    def from_baseline(cls,base):
        head=cls()
        if hasattr(base,'position_reader'):
            head.position_reader=TextPositionReader()
        missing,extra=head.load_state_dict(base.state_dict(),strict=False)
        if extra or set(missing)!={k for k in head.state_dict() if k.startswith('row_residual.')}:
            raise ValueError('Could not transfer all shared editor parameters')
        return head

    def forward(self,guide,paired,old,valid,text,text_mask):
        features=self.source_features(guide,paired,valid,text,text_mask)
        revised,offsets,exact,shared_write=self.symbol_parameters(features,guide,old,valid,text,text_mask)
        lane_delta,row_bias,change_bias=self.row_residual(features).split((4,256,16),dim=-1)
        lane_write=shared_write+lane_delta
        unary=self.with_source_pointer(revised,old,lane_write)
        old_codes=(old*self.places).sum(-1)
        joint=unary.flatten(-2)@self.row_basis.T + row_bias
        joint=joint+change_bias.gather(-1,self.changed_lanes[old_codes])
        return joint,offsets,exact,lane_write


def _transitions():
    # There are 16 possible held-key masks at a time and at most 3**4 legal rows.
    codes=np.zeros((16,81),np.int64)
    next_state=np.zeros_like(codes)
    valid=np.zeros_like(codes,dtype=bool)
    for state in range(16):
        held=(state&BITS)!=0
        allowed=np.where(held,(SYMBOLS==EMPTY)|(SYMBOLS==TAIL),SYMBOLS!=TAIL).all(-1)
        selected=np.flatnonzero(allowed)
        codes[state,:len(selected)]=selected
        sym=SYMBOLS[selected]
        next_state[state,:len(selected)]=(((sym==HEAD)|((sym==EMPTY)&held))*BITS).sum(-1)
        valid[state,:len(selected)]=True
    return codes,next_state,valid


ROW_CODES,NEXT,VALID=_transitions()


class JointRowSampler:
    def __init__(self,outputs,legal,temperature=1.,top_p=.95):
        if not np.isfinite(temperature) or temperature<=0 or not 0<top_p<=1:
            raise ValueError('Invalid joint sampling parameters')
        scores,self.offset,self.exact,self.write=(v.detach().cpu().numpy() for v in outputs)
        if scores.shape!=(len(legal),256) or legal.shape[1:]!=(4,4):
            raise ValueError('Expected a four-lane score and row distribution')
        playable=np.logical_and.reduce([legal[:,lane,SYMBOLS[:,lane]] for lane in range(4)])
        masked=np.where(playable,scores.astype(np.float64)/temperature,-np.inf)
        weights=np.where(VALID,masked[:,ROW_CODES],-np.inf)
        self.weights=weights-logsumexp(weights,axis=-1,keepdims=True)
        n=len(legal)
        self.suffix=np.full((n+1,16),-np.inf)
        self.suffix[n,0]=0
        for i in range(n-1,-1,-1):
            self.suffix[i]=np.logaddexp.reduce(self.weights[i]+self.suffix[i+1,NEXT],axis=1)
        self.top_p=top_p

    def sample(self,original,seed):
        n=len(self.weights)
        if original.shape!=(n,4):
            raise ValueError('Expected the owned source score for this interval')
        rng=np.random.default_rng(seed)
        state=0
        tags=np.empty_like(original)
        for i in range(n):
            logp=self.weights[i,state]+self.suffix[i+1,NEXT[state]]
            if not np.isfinite(logp.max()):
                raise ValueError('No playable joint continuation')
            probs=np.exp(logp-logp.max())
            order=np.argsort(-probs,kind='stable')
            cumulative=np.cumsum(probs[order])
            count=min(len(order),int(np.searchsorted(cumulative,self.top_p*cumulative[-1],side='left'))+1)
            choice=order[int(np.searchsorted(cumulative[:count],rng.random()*cumulative[count-1],side='right'))]
            tags[i]=SYMBOLS[ROW_CODES[state,choice]]
            state=NEXT[state,choice]
        if state:
            raise ValueError('A hold survived the selection output')
        copied=(tags==original)&(self.write<0)
        return tags,np.where(copied|(self.exact>=0),0.,self.offset)
