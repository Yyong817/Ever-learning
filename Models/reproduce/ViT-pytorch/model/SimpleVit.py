import torch
from torch import nn


def pair(t):
    return t if isinstance(t,tuple) else (t,t)


def posemb_sincos_2d(h, w, dim, temperature: int = 10000, dtype = torch.float32):
    y,x = torch.meshgrid(torch.arange(h),torch.arange(w),indexing = 'ij')
    assert (dim % 4) == 0 and dim >= 8,'dim must divisable by 4'
    omega = torch.arange(dim // 4) / (dim//4 - 1)
    omega = 1.0 / (temperature ** omega)

    #这里加[:,None]与[None,:]的作用是为了增加维度，方便pytorch自动广播
    y = y.flatten()[:,None] *omega[None,:] 
    x = x.flatten()[:,None] *omega[None,:]

    pos = torch.cat([x.sin(),x.cos(),y.sin(),y.cos()],dim = 1)
    return pos.to(dtype = dtype)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim,hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim,dim)
        )
    def forward(self,x):
        return  self.net(x)
    

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        assert (dim % heads) == 0,'dim must divisiable by heads'
        inner_dim = heads * dim_head


        self.to_qkv = nn.Linear(dim,inner_dim*3,bias = False)

        self.norm = nn.LayerNorm(dim)
       
        self.to_out = nn.Linear(inner_dim,dim)


    def forward(self,x):
        b,n,d = x.shape
        x = self.norm(x)
        q,k,v = self.to_qkv(x).chunk(3,dim = -1)

        q = q.view(b,n,self.heads,self.dim_head).transpose(1,2)
        k = k.view(b,n,self.heads,self.dim_head).transpose(1,2)
        v = v.view(b,n,self.heads,self.dim_head).transpose(1,2)

        atten_score = q @ k.transpose(2,3)
        atten_weights = torch.softmax(atten_score / (self.dim_head**0.5),dim = -1)

        context = (atten_weights @ v).transpose(1,2).contiguous().view(b,n,self.heads*self.dim_head)

        out  = self.to_out(context)

        return out
    

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.ModuleList([])
        for _ in range(depth):
            self.net.append(nn.ModuleList([
                Attention(dim,heads,dim_head),
                FeedForward(dim,mlp_dim)
            ]))
    def forward(self,x):
        for attn,ffd in self.net:
            x = attn(x) + x
            x = ffd(x) + x
        return self.norm(x)
    


class SimpleViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels = 3, dim_head = 64):
        super().__init__()
        self.image_height,self.image_width = pair(image_size)
        self.patch_height,self.patch_width = pair(patch_size)

        assert self.image_height % self.patch_height == 0, \
        "image height must be divisible by patch height"

        assert self.image_width % self.patch_width == 0, \
            "image width must be divisible by patch width"

        self.num_patch = (self.image_height // self.patch_height) * (self.image_width // self.patch_width)

        self.patch_dim = self.patch_height * self.patch_width * channels

        self.to_patch_embedding = nn.Sequential(
            nn.LayerNorm(self.patch_dim),
            nn.Linear(self.patch_dim,dim),
            nn.LayerNorm(dim)
        )

        self.to_latent = nn.Identity()

        self.pos_embeding = posemb_sincos_2d(self.image_height // self.patch_height, self.image_width // self.patch_width, dim)

        self.transformer = Transformer(dim,depth,heads,dim_head,mlp_dim)

        self.mlp = nn.Linear(dim,num_classes)

    def forward(self,img):
        device = img.device

        b,c,h,w = img.shape

        #(b,c,h,w) -> (b,c,h//self.patch_height,w//self.patch_width,self.patch_height,self.patch_width)
        img_tokens = img.unfold(2,self.patch_height,self.patch_height).unfold(3,self.patch_width,self.patch_width) 
        img_tokens = img_tokens.permute(0,2,3,4,5,1).contiguous().view(b,-1,self.patch_width*self.patch_height*c)

        img_tokens = self.to_patch_embedding(img_tokens)

        img_tokens += self.pos_embeding.to(device)

        out = self.transformer(img_tokens)

        out = out.mean(dim = 1)

        return self.mlp(out) 