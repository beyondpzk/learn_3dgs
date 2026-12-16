"""Original illustrations; fixed seed; all scenes are synthetic."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
from matplotlib import font_manager
from lab import fit_center

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'figures'
OUT.mkdir(exist_ok=True)
font_paths = [Path('/System/Library/Fonts/Supplemental/Songti.ttc'),
              Path('/System/Library/Fonts/PingFang.ttc')]
for p in font_paths:
    if p.exists():
        font_manager.fontManager.addfont(str(p))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(p)).get_name()
        break
else:
    plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'mathtext.fontset':'dejavusans','axes.unicode_minus':False,'pdf.fonttype':42,'figure.facecolor':'white'})
BLUE, TEAL, ORANGE = '#235789','#008891','#D98236'
rng = np.random.default_rng(20261105)

def save(fig, name):
    fig.savefig(OUT/f'{name}.pdf', bbox_inches='tight', pad_inches=.15)
    plt.close(fig)

def ellipse(ax, mu, cov, r=1, **kw):
    eig, vec = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vec[1,1],vec[0,1]))
    ax.add_patch(Ellipse(mu,2*r*np.sqrt(eig[1]),2*r*np.sqrt(eig[0]),angle=angle,**kw))

# Cover: a synthetic cloud of ellipsoids, not reconstructed data.
fig = plt.figure(figsize=(10,5.4))
ax = fig.add_subplot(111, projection='3d')
u,v=np.meshgrid(np.linspace(0,2*np.pi,22),np.linspace(0,np.pi,12))
for i in range(38):
    a = 2*np.pi*i/38
    center = np.array([1.9*np.cos(a),1.2*np.sin(a),.4*np.sin(2*a)])
    sx,sy,sz=.23,.13,.18
    ax.plot_surface(center[0]+sx*np.cos(u)*np.sin(v),center[1]+sy*np.sin(u)*np.sin(v),
                    center[2]+sz*np.cos(v),color=plt.cm.viridis(i/38),alpha=.6,linewidth=0)
ax.view_init(25,-58); ax.set_axis_off(); ax.set_box_aspect([4.6,3.1,1.8], zoom=1.5)
save(fig,'cover')

fig,ax=plt.subplots(figsize=(10,3.5)); ax.set_xlim(0,10);ax.set_ylim(0,3.5);ax.axis('off')
def box(x,y,w,text,color=BLUE):
    ax.add_patch(FancyBboxPatch((x,y),w,.67,boxstyle='round,pad=0.10',facecolor=color,edgecolor='none'))
    ax.text(x+w/2,y+.335,text,ha='center',va='center',color='white')
def arrow(a,b): ax.annotate('',b,a,arrowprops=dict(arrowstyle='->',lw=1.5,color=BLUE))
box(.1,2.3,1.6,'多视图照片');box(2.3,2.3,1.5,'SfM 相机 / 点');box(4.5,2.3,1.5,'初始化高斯');box(7,2.3,2.2,'渲染 + 图像损失')
arrow((1.8,2.64),(2.15,2.64));arrow((3.9,2.64),(4.35,2.64));arrow((6.1,2.64),(6.85,2.64))
box(4.5,.5,1.5,'训练后的高斯',TEAL);box(7,.5,2.2,'新视角图像',TEAL)
arrow((8.1,2.2),(5.4,1.28));ax.text(6.45,1.7,'更新参数 / 增删',ha='center',fontsize=10)
arrow((6.1,.84),(6.85,.84));ax.text(7.1,.15,'使用新的相机',color=TEAL)
save(fig,'pipeline')

fig,axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
a=axes[0];a.plot([0,4.5],[0,0],color='gray');a.axvline(1,color=TEAL,lw=2)
a.plot([0,4],[0,1.6],color=BLUE);a.scatter([0,2,4],[0,.8,1.6],color=[ORANGE,BLUE,BLUE])
a.text(0,-.3,'相机中心');a.text(1.05,-.3,'虚拟成像平面');a.text(3,1.55,'同一射线');a.set(xlabel='深度 Z',ylabel='横向 X',ylim=(-.5,2))
z=np.linspace(1,6,150);axes[1].plot(z,800*.2/z,color=BLUE,lw=2)
axes[1].set(xlabel='深度 Z（米）',ylabel='相对主点的位移（像素）',title='固定 X = 0.2 米，焦距 800 像素');axes[1].grid(alpha=.2)
save(fig,'camera')

fig,axes=plt.subplots(1,3,figsize=(10,3.2),layout='constrained');x=np.linspace(-4,4,300)
for s,c in zip([.5,1,2],[BLUE,TEAL,ORANGE]): axes[0].plot(x,np.exp(-x*x/(2*s*s)),label=f's = {s}',color=c)
axes[0].legend(fontsize=9);axes[0].set(title='一维：尺度控制宽度',xlabel='x',ylabel='核值')
a=.6;rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
for ax,cov,title in [(axes[1],np.eye(2),'各向同性'),(axes[2],rot@np.diag([1.8,.25])@rot.T,'各向异性 + 旋转')]:
    for r in [1,2]:ellipse(ax,[0,0],cov,r,fill=False,edgecolor=TEAL,lw=2,alpha=1/r)
    vals,vec=np.linalg.eigh(cov)
    for i in range(2):
        d=vec[:,i]*np.sqrt(vals[i])*2;ax.plot([-d[0],d[0]],[-d[1],d[1]],'--',color='gray',lw=.8)
    ax.set(xlim=(-3,3),ylim=(-3,3),aspect='equal',title=title,xlabel='x',ylabel='y')
save(fig,'gaussian')

fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
mean=np.array([.5,.15,2]);base=np.diag([.07,.045,.12])**2
for ax,scale,title in zip(axes,[1,4],['小尺度：局部近似较好','大尺度：非线性效应增强']):
    cov=base*scale**2;pts=mean+rng.standard_normal((6000,3))*np.sqrt(np.diag(cov));pts=pts[pts[:,2]>.15]
    uv=800*pts[:,:2]/pts[:,2,None]
    ax.scatter(uv[:,0],uv[:,1],s=1,alpha=.13,color=ORANGE,rasterized=True)
    j=np.array([[400,0,-100],[0,400,-30]])
    ellipse(ax,800*mean[:2]/mean[2],j@cov@j.T,2,fill=False,edgecolor=BLUE,lw=2)
    ax.set(title=title,xlim=(-250,750),ylim=(-350,450),aspect='equal',xlabel='u - cx（像素）',ylabel='v - cy（像素）')
save(fig,'projection')

fig,axes=plt.subplots(1,3,figsize=(10,3.2),layout='constrained')
x,y=np.meshgrid(np.linspace(-2,2,220),np.linspace(-1.5,1.5,160))
a=.85*np.exp(-((x+.45)**2/.7+y*y/.5)/2);b=.8*np.exp(-((x-.45)**2/.7+y*y/.5)/2)
red=np.stack([a,np.zeros_like(a),(1-a)*b],axis=-1);blue=np.stack([(1-b)*a,np.zeros_like(a),b],axis=-1)
for ax,img,t in zip(axes[:2],[red,blue],['红在前','蓝在前']):ax.imshow(img,origin='lower');ax.set_title(t);ax.axis('off')
ax=axes[2];bottom=np.zeros(2)
for values,c,l in [([.6,.3],'#DC5353','红色权重'),([.2,.5],BLUE,'蓝色权重'),([.2,.2],'#CCCCCC','背景残余')]:
    ax.bar([0,1],values,bottom=bottom,color=c,label=l,width=.5);bottom+=values
ax.set_xticks([0,1],['红在前','蓝在前']);ax.set_ylim(0,1.38);ax.legend(fontsize=8,loc='upper center',ncol=1);ax.set_ylabel('颜色权重')
save(fig,'compositing')

fig,axes=plt.subplots(1,2,figsize=(10,3.3),layout='constrained');t=np.linspace(0,2*np.pi,360)
for val,c,l in [(np.ones_like(t)*.5,BLUE,'固定颜色'),(.5+.22*np.cos(t),TEAL,'平滑方向变化'),(.35+.6*np.exp(5*(np.cos(t)-1)),ORANGE,'窄高光目标')]:
    axes[0].plot(np.degrees(t),val,color=c,label=l,lw=2)
axes[0].set(xlabel='圆周观察角度（度）',ylabel='单通道颜色',ylim=(0,1));axes[0].legend(fontsize=9)
axes[1].axis('off');axes[1].text(.05,.8,'最高阶 L     每通道基函数数     RGB 系数总数',fontsize=11)
for i,L in enumerate([0,1,2,3]):axes[1].text(.1,.62-i*.15,f'{L}                       {(L+1)**2:2d}                        {3*(L+1)**2:2d}',fontsize=12,color=BLUE)
save(fig,'appearance')

fig,axes=plt.subplots(1,3,figsize=(10,3),layout='constrained')
for ax,title in zip(axes,['克隆：补充局部容量','分裂：细化大高斯','裁剪：移除低贡献']):
    ax.set(xlim=(0,4),ylim=(0,3),aspect='equal',title=title);ax.axis('off')
axes[0].add_patch(Ellipse((.7,1.5),.5,.8,angle=20,color=BLUE,alpha=.6))
for p in [(2.7,1.4),(3.1,1.7)]:axes[0].add_patch(Ellipse(p,.5,.8,angle=20,color=TEAL,alpha=.5))
axes[1].add_patch(Ellipse((.7,1.5),1,1.8,angle=-20,color=BLUE,alpha=.6))
for p in [(2.7,1.1),(3,1.9)]:axes[1].add_patch(Ellipse(p,.65,.95,angle=-20,color=TEAL,alpha=.6))
axes[2].add_patch(Ellipse((.7,1.5),.8,1,color=BLUE,alpha=.15));axes[2].text(2.7,1.4,'移除',color='gray')
for ax in axes:ax.annotate('',(2.35,1.5),(1.4,1.5),arrowprops=dict(arrowstyle='->',color=ORANGE,lw=2))
save(fig,'density')

fig,axes=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for ax in axes:
    ax.set(xlim=(0,8),ylim=(0,5),aspect='equal',xlabel='块列',ylabel='块行');ax.set_xticks(range(9));ax.set_yticks(range(6));ax.grid(alpha=.35)
axes[0].add_patch(Ellipse((3.6,2.5),4.8,1.5,angle=25,color=TEAL,alpha=.45));axes[0].set_title('椭圆跨越多个图像块')
for x0 in range(1,7):
    for y0 in range(1,4):axes[1].add_patch(plt.Rectangle((x0,y0),1,1,color=ORANGE,alpha=.17))
axes[1].add_patch(Ellipse((3.6,2.5),4.8,1.5,angle=25,fill=False,edgecolor=TEAL,lw=2));axes[1].set_title('保守包围范围会增加候选块')
save(fig,'tiles')

initial,target,final,loss,mu,_=fit_center()
fig,axes=plt.subplots(1,3,figsize=(10,3),layout='constrained')
for ax,img,title in zip(axes[:2],[initial,target],['初始中心 (-0.5, -0.35)','目标中心 (0.5, 0.3)']):
    ax.imshow(img,extent=[-2,2,-2,2],origin='lower',cmap='viridis',vmin=0,vmax=1);ax.set_title(title,fontsize=10);ax.set_xlabel('x');ax.set_ylabel('y')
axes[2].semilogy(loss,color=TEAL,lw=2);axes[2].set(title='中心优化的损失',xlabel='迭代',ylabel='MSE');axes[2].grid(alpha=.2)
from matplotlib.ticker import FuncFormatter, NullFormatter
axes[2].yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:.0e}'))
axes[2].yaxis.set_minor_formatter(NullFormatter())
save(fig,'fit')

# Shared rig and scene editing: original synthetic demonstration.
from scene_lab import scene, rig_cameras, assemble, render_views, TRUE_COLORS
bg_demo, actor_demo = scene()
rig_demo = rig_cameras()
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
ax.scatter(bg_demo[0][bg_demo[2]==0,0],bg_demo[0][bg_demo[2]==0,1],s=22,color=BLUE,label='静态建筑高斯')
for c,T in enumerate(rig_demo):
    origin=T[:2,3]; direction=T[:2,2]
    ax.scatter(*origin,color=TEAL,s=25)
    ax.annotate('',origin+2*direction,origin,arrowprops=dict(arrowstyle='->',color=TEAL,lw=1.8))
    ax.text(*(origin+2.45*direction),f'C{c}',ha='center',va='center')
ax.plot([4,4],[-1.2,1.2],'--',color=ORANGE,label='演员轨迹')
for t in [0,1]:
    actor_mu=assemble(bg_demo,actor_demo,t)[0][-len(actor_demo[0]):]
    ax.scatter(actor_mu[:,0],actor_mu[:,1],color=ORANGE,s=45,alpha=.5+.4*t)
    ax.text(4.6,-1.2+2.4*t,f't = {t}',color=ORANGE)
ax.set(xlim=(-8,9),ylim=(-8,8),xlabel='世界 X（米）',ylabel='世界 Y（米）',aspect='equal')
ax.legend(loc='upper right',fontsize=9);ax.grid(alpha=.15)
save(fig,'rig_scene')

fig,axes=plt.subplots(2,6,figsize=(12,4),layout='constrained')
for row,t in enumerate([0,1]):
    views=render_views(assemble(bg_demo,actor_demo,t),rig_demo,np.eye(4),TRUE_COLORS)
    for c,view in enumerate(views):
        axes[row,c].imshow(np.clip(view,0,1));axes[row,c].set_title(f't={t} / C{c}',fontsize=10);axes[row,c].axis('off')
save(fig,'surround_demo')

print(f'Generated {len(list(OUT.glob("*.pdf")))} PDF figures in {OUT}')
