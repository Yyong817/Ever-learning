import torch
from torch import nn


def pair(t):
    return t if isinstance(t,tuple) else (t,t)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim,hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim,dim),
            nn.Dropout(dropout)
        )

    def forward(self,x):
        return self.net(x)
    
class Attention(nn.Module):
    def __init__(self,dim,heads=8,dim_heads=64,dropout = 0.):
        super().__init__()
        inner_dim = heads * dim_heads


        self.project_out = not (heads == 1 and dim_heads == dim)
        self.heads = heads
        self.dim_heads = dim_heads
        
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim,3*inner_dim,bias = False)
        self.norm = nn.LayerNorm(dim)
        
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim,dim),
            nn.Dropout(dropout)
        ) if self.project_out else nn.Identity()
    
    def forward(self,x):
        x = self.norm(x)
        b,n,_ = x.shape
        qkv = self.to_qkv(x).chunk(3,dim = -1)
        q,k,v = qkv[0],qkv[1],qkv[2]
        q = q.view(b,n,self.heads,self.dim_heads).transpose(1,2)
        k = k.view(b,n,self.heads,self.dim_heads).transpose(1,2)
        v = v.view(b,n,self.heads,self.dim_heads).transpose(1,2)


        atten_score = q @ k.transpose(2,3)
        atten_weights = torch.softmax(atten_score / self.dim_heads ** 0.5,dim = -1)
        atten_weights = self.dropout(atten_weights)
        context = (atten_weights @ v).transpose(1,2)
        
        context = context.contiguous().view(b,n,self.heads * self.dim_heads)

        return self.to_out(context)


class Transformer(nn.Module):
    def __init__(self,dim,depth,heads,dim_heads,mlp_dim,dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layer = nn.ModuleList([])
        
        for _ in range(depth):
            self.layer.append(nn.ModuleList([
                Attention(dim,heads,dim_heads,dropout),
                FeedForward(dim,mlp_dim,dropout)
            ]))
        
    def forward(self,x):
        for attn,ffd in self.layer:
            x = attn(x) + x
            x = ffd(x) + x
        return self.norm(x)
    

class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()

        
        self.image_height,self.image_weight = pair(image_size)

        self.patch_size_height,self.patch_size_weight = pair(patch_size)
        
        self.num_patchs = (self.image_height // self.patch_size_height) * (self.image_weight // self.patch_size_weight)

        assert pool in {'cls','mean'},'pool type must be cls or mean'
        num_cls_tokens = 1 if pool == 'cls' else 0

        self.patchs_dim = channels * self.patch_size_height * self.patch_size_weight

        self.patchs_to_embedding = nn.Sequential(
            nn.LayerNorm(self.patchs_dim),
            nn.Linear(self.patchs_dim,dim),
            nn.LayerNorm(dim)
        ) 

        self.cls = nn.Parameter(torch.randn(num_cls_tokens,dim))
        self.pos_embeding = nn.Parameter(torch.randn(self.num_patchs+num_cls_tokens,dim))
        self.emb_dropout = nn.Dropout(emb_dropout)
        self.pool = pool

        self.transformer = Transformer(dim,depth,heads,dim_head,mlp_dim,dropout)

        self.mlp_heads = nn.Linear(dim,num_classes) if num_classes > 0 else None

    def forward(self,x):
        b,c,h,w = x.shape

        pw = self.patch_size_weight
        ph = self.patch_size_height

        assert w % pw == 0,'w must divissble by pw'
        assert h % ph == 0,'h must divisable by ph'


        cls_tokens = self.cls.unsqueeze(0).expand(b,-1,-1)
        
        token_patchs = x.unfold(2,ph,ph).unfold(3,pw,pw)  # (b,c,h,w) -> (b,c,h//ph,w//pw,ph,pw)
        token_patchs = token_patchs.permute(0,2,3,4,5,1).contiguous().view(b,-1,ph*pw*c)
        token_patchs = self.patchs_to_embedding(token_patchs)

        token = torch.cat([cls_tokens,token_patchs],dim = 1)
        seq = token.shape[1]

        token = token + self.pos_embeding[:seq]
        token = self.emb_dropout(token)

        out = self.transformer(token)

        if self.mlp_heads is None:
            return out

        out = out.mean(dim = 1) if self.pool == 'mean' else out[:,0]

        return self.mlp_heads(out)
