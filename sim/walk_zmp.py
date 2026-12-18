# /// script
# requires-python = ">=3.12"
# dependencies = ["mujoco", "numpy", "pillow"]
# ///
"""Walking check without learning: ZMP preview control (Kajita 2003) + whole-body IK, tracked by the model's own torque-limited
position actuators, with body-tilt and CoM feedback. Masses are scaled to MASS kg (fasteners, wiring and covers included).

    uv run sim/walk_zmp.py sim/humanoid_streamlined/scene.xml 0.15 run sim/walk_zmp_streamlined      # pushes, grip, weak motors
    BUDGET=70 uv run sim/walk_zmp.py <scene.xml> <step m> search <gains file, no .json>               # find the gains

Environment: MASS (44.3), TS step time (0.6 s), PH push moment in steps (6.35). The recovery-step gain (the 7th) is experimental:
any value above 0 tried so far made the robot fall, so the search leaves it at 0."""
import sys,json,math,os
import numpy as np, mujoco
X=sys.argv[1]; STEP=float(sys.argv[2]); MODE=sys.argv[3]; OUT=sys.argv[4]
import os
TSX=float(os.environ.get('TS','.6'))
NS=14; TS=TSX; DS=.2; DT=.005; g=9.81
m=mujoco.MjModel.from_xml_path(X)
MT=float(os.environ.get('MASS','44.3'));_f=MT/m.body_subtreemass[0];m.body_mass[:]*=_f;m.body_inertia[:]*=_f;mujoco.mj_setConst(m,mujoco.MjData(m))
d=mujoco.MjData(m); k=mujoco.MjData(m)
nm=lambda t,i: mujoco.mj_id2name(m,t,i)
J={nm(mujoco.mjtObj.mjOBJ_JOINT,i):i for i in range(m.njnt)}; qa=lambda n:m.jnt_qposadr[J[n]]; va=lambda n:m.jnt_dofadr[J[n]]
LEG=[f'{j}_{s}' for s in('left','right') for j in('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]
if m.nkey: mujoco.mj_resetDataKeyframe(m,k,0)
for s in('left','right'):
    k.qpos[qa(f'elbow_{s}')]=math.radians(-30)
    for j,a in(('hip_pitch',-22),('knee',44),('ankle_pitch',-22)): k.qpos[qa(f'{j}_{s}')]=math.radians(a)
mujoco.mj_forward(m,k)
F=[m.body(f'foot_{s}').id for s in('left','right')]
def sole(D):
    lo=1e9
    for gi in range(m.ngeom):
        if m.geom_bodyid[gi] in F and m.geom_contype[gi]:
            if m.geom_type[gi]==mujoco.mjtGeom.mjGEOM_MESH:
                me=m.geom_dataid[gi]; v=m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me]+m.mesh_vertnum[me]]
                z=(D.geom_xmat[gi].reshape(3,3)@v.T).T[:,2]+D.geom_xpos[gi][2]
            else: z=[D.geom_xpos[gi][2]-m.geom_size[gi][2]]
            lo=min(lo,min(z))
    return lo
k.qpos[2]-=sole(k); mujoco.mj_forward(m,k)
R0=[k.xmat[f].reshape(3,3).copy() for f in F]; f0=[k.xpos[f].copy() for f in F]; com0=k.subtree_com[0].copy(); zc=com0[2]
mass=m.body_subtreemass[0]
# foot contact centre relative to the foot body: the sole spans heel to toe, aim near its middle
cx=.02
# plan
n=int((NS*TS+2.4)/DT); px=np.zeros(n+400); py=np.zeros(n+400); foot=np.zeros((n,2,3)); foot[:]=np.array(f0)
t0=int(1.0/DT); st=int(TS/DT); ds=int(DS/DT); mid=(f0[0][:2]+f0[1][:2])/2
px[:]=mid[0]+cx; py[:]=mid[1]
cur=[f.copy() for f in f0]
for i in range(NS):
    sw=i%2; su=1-sw; a=t0+i*st; b=a+st
    tgt=cur[sw].copy(); tgt[0]=cur[su][0]+(STEP if i<NS-1 else 0)
    px[a:]=cur[su][0]+cx; py[a:]=cur[su][1]*.92
    for q in range(a,min(n,b)):
        ph=np.clip((q-a-ds*.5)/(st-ds),0,1); s=ph*ph*(3-2*ph)
        foot[q,sw]=cur[sw]+(tgt-cur[sw])*s; foot[q,sw,2]=cur[sw][2]+.05*math.sin(math.pi*ph)**2
    foot[b:,sw]=tgt; cur[sw]=tgt
e=t0+NS*st; px[e:]=(cur[0][0]+cur[1][0])/2+cx; py[e:]=(cur[0][1]+cur[1][1])/2
# smooth ZMP over double support
ker=np.ones(ds)/ds; sm=lambda p:np.convolve(np.pad(p,(ds//2,ds-ds//2-1),'edge'),ker,'valid')
px,py=sm(px),sm(py)
A=np.array([[1,DT,DT*DT/2],[0,1,DT],[0,0,1]]);B=np.array([[DT**3/6],[DT*DT/2],[DT]]);C=np.array([[1,0,-zc/g]])
Ab=np.block([[np.ones((1,1)),C@A],[np.zeros((3,1)),A]]);Bb=np.vstack([C@B,B]);Q=np.diag([1.,0,0,0]);Rr=1e-6
P=Q.copy()
for _ in range(6000):
    K=np.linalg.solve(Rr+Bb.T@P@Bb,Bb.T@P@Ab); P2=Ab.T@P@Ab-Ab.T@P@Bb@K+Q
    if np.abs(P2-P).max()<1e-9: break
    P=P2
Ac=Ab-Bb@K; G=[];Xx=-Ac.T@P@np.array([[1],[0],[0],[0]])
G.append(-K[0,0])
for i in range(1,320):
    G.append((np.linalg.solve(Rr+Bb.T@P@Bb,Bb.T@Xx)).item()); Xx=Ac.T@Xx
def preview(p,x0):
    x=np.array([[x0],[0.],[0.]]);E=0;o=[]
    for i in range(n):
        E+=(C@x).item()-p[i]; u=-K[0,0]*E-(K[:,1:]@x).item()-sum(G[j]*p[i+j] for j in range(1,320)); x=A@x+B*u; o.append(x[0,0])
    return np.array(o)
cxr,cyr=preview(px,com0[0]),preview(py,com0[1])
# whole-body IK: base position + 12 leg joints; targets: CoM, both feet, pelvis upright
dof=[0,1,2,3,4,5]+[va(j) for j in LEG]; ref=np.zeros((n,m.nq)); Jp,Jr,Jc=(np.zeros((3,m.nv)) for _ in range(3))
worst=0; rot=lambda Rt,Rc:.5*sum(np.cross(Rc[:,a],Rt[:,a]) for a in range(3)); Rb0=k.xmat[1].reshape(3,3).copy()
base=m.jnt_bodyid[0]; Rb0=k.xmat[base].reshape(3,3).copy()
for i in range(n):
    for it in range(6):
        mujoco.mj_kinematics(m,k); mujoco.mj_comPos(m,k); er=[];JJ=[]
        mujoco.mj_jacSubtreeCom(m,k,Jc,0); er.append(np.array([cxr[i],cyr[i],zc])-k.subtree_com[0]); JJ.append(Jc[:,dof].copy())
        for q in(0,1):
            mujoco.mj_jacBody(m,k,Jp,Jr,F[q]); er+= [foot[i,q]-k.xpos[F[q]],rot(R0[q],k.xmat[F[q]].reshape(3,3))]; JJ+=[Jp[:,dof].copy(),Jr[:,dof].copy()]
        mujoco.mj_jacBody(m,k,Jp,Jr,base); er.append(rot(Rb0,k.xmat[base].reshape(3,3))); JJ.append(Jr[:,dof].copy())
        er=np.concatenate(er); 
        if np.abs(er).max()<2e-5: break
        JJ=np.vstack(JJ); dq=np.zeros(m.nv); dq[dof]=JJ.T@np.linalg.solve(JJ@JJ.T+1e-6*np.eye(len(er)),er); mujoco.mj_integratePos(m,k.qpos,dq,1)
    worst=max(worst,np.abs(er).max()); ref[i]=k.qpos
lim=0
for j in LEG:
    v=ref[:,qa(j)]; lo,hi=m.jnt_range[J[j]]; lim=max(lim,(lo-v.min()),(v.max()-hi))

sub=max(1,round(DT/m.opt.timestep)); act={}
for a in range(m.nu):
    if m.actuator_trntype[a]==mujoco.mjtTrn.mjTRN_JOINT: act[nm(mujoco.mjtObj.mjOBJ_JOINT,m.actuator_trnid[a,0])]=a
tot=mass*g

W0=math.sqrt(g/zc); e0=t0+NS*st
def sim(G,push=(0,0),sc=1.,render=None,fr=None,step=True):
    """G: ankle CoM gain, ankle tilt, ankle rate, hip tilt, hip rate, CoM-velocity gain, recovery-step gain."""
    kx,kt,kw,ht,hw,kv,ks=G
    m.actuator_forcerange[:]=F0*sc; m.geom_friction[:,0]=FR0*(fr or 1)
    d=mujoco.MjData(m); d.qpos[:]=ref[0]; mujoco.mj_forward(m,d); kk=mujoco.MjData(m); kk.qpos[:]=ref[0]
    tq={j:[] for j in act}; tilt=[];fell=None;frames=[];err=0.; Sf=np.zeros((2,2)); Sc=np.zeros(2); Sn=np.zeros(2); S0=np.zeros(2); Sc0=np.zeros(2); big=0
    if render:
        m.vis.global_.offwidth=960;m.vis.global_.offheight=540;ren=mujoco.Renderer(m,540,960);cam=mujoco.MjvCamera();cam.distance=2.3;cam.azimuth=125;cam.elevation=-8
    for i in range(n):
        R=d.xmat[base].reshape(3,3); roll,pitch=math.atan2(R[2,1],R[2,2]),-math.asin(np.clip(R[2,0],-1,1)); w=R@d.qvel[3:6]
        c=d.subtree_com[0][:2]; mujoco.mj_subtreeVel(m,d); v=d.subtree_linvel[0][:2]; j=min(i+1,n-1); vr=np.array([(cxr[j]-cxr[i])/DT,(cyr[j]-cyr[i])/DT])
        pc=np.array([cxr[i],cyr[i]]); swing=-1
        if step and t0<=i<e0:
            a=(i-t0)%st; swing=((i-t0)//st)%2; su=1-swing; ph=np.clip((a-ds*.5)/(st-ds),0,1)
            if a==0: Sc0=Sn.copy() if i>t0 else Sc0; S0=Sf[swing].copy()
            Sc=Sc+(Sn-Sc)*min(1,DT/.06) if a<ds else Sc
            if a>=ds*.5 and ph<.8:
                e=(c-pc-Sc)+(v-vr)/W0; tr=(st-a)*DT; new=Sc+ks*np.where(np.abs(e)<.008,0,e)*min(math.exp(W0*tr),6.)*1.
                rel=new-Sf[su]; rel[0]=np.clip(rel[0],-.25,.25); lo,hi=(-.08,.25) if swing==0 else (-.25,.08); rel[1]=np.clip(rel[1],lo,hi); tg=Sf[su]+rel
                if not(a*DT>ds*DT): Sn2=tg
                Sn=tg if a<ds else Sn+(tg-Sn)*min(1,DT/.03)
                big=max(big,float(np.abs(Sn-Sc).max()))
            s=ph*ph*(3-2*ph); Sf[swing]=S0+(Sn-S0)*s if ph<1 else Sf[swing]
        elif i>=e0: Sc=Sc+(Sf.mean(0)-Sc)*min(1,DT/.1)
        tc=pc+Sc
        for it in range(2):
            mujoco.mj_kinematics(m,kk); mujoco.mj_comPos(m,kk); er=[];JJ=[]
            mujoco.mj_jacSubtreeCom(m,kk,Jc,0); er.append(np.array([tc[0],tc[1],zc])-kk.subtree_com[0]); JJ.append(Jc[:,dof].copy())
            for q_ in(0,1):
                mujoco.mj_jacBody(m,kk,Jp,Jr,F[q_]); er+=[foot[i,q_]+np.array([Sf[q_][0],Sf[q_][1],0])-kk.xpos[F[q_]],rot(R0[q_],kk.xmat[F[q_]].reshape(3,3))]; JJ+=[Jp[:,dof].copy(),Jr[:,dof].copy()]
            mujoco.mj_jacBody(m,kk,Jp,Jr,base); er.append(rot(Rb0,kk.xmat[base].reshape(3,3))); JJ.append(Jr[:,dof].copy())
            E=np.concatenate(er); JJ=np.vstack(JJ); dq=np.zeros(m.nv); dq[dof]=JJ.T@np.linalg.solve(JJ@JJ.T+1e-5*np.eye(len(E)),E); mujoco.mj_integratePos(m,kk.qpos,np.clip(dq,-.15,.15),1)
            for jn in LEG: kk.qpos[qa(jn)]=np.clip(kk.qpos[qa(jn)],*m.jnt_range[J[jn]])
        q=kk.qpos.copy()
        ex,ey=np.clip(c-tc,-.06,.06)+kv*np.clip(v-vr,-.4,.4)
        for si,s in enumerate(('left','right')):
            lf=foot[i,si,2]-f0[si][2]
            if lf<.003:
                q[qa(f'ankle_pitch_{s}')]+=np.clip(kx*ex+kt*pitch+kw*w[1],-.2,.2); q[qa(f'ankle_roll_{s}')]-=np.clip(kx*ey-kt*roll-kw*w[0],-.15,.15)
                q[qa(f'hip_pitch_{s}')]+=np.clip(ht*pitch+hw*w[1],-.2,.2); q[qa(f'hip_roll_{s}')]+=np.clip(ht*roll+hw*w[0],-.2,.2)
            else:
                q[qa(f'hip_pitch_{s}')]-=np.clip(pitch,-.3,.3)*.8; q[qa(f'hip_roll_{s}')]-=np.clip(roll,-.3,.3)*.8
        for jn,a_ in act.items(): d.ctrl[a_]=q[m.jnt_qposadr[J[jn]]]
        tt=i*DT-(1.0+PH*TS); d.xfrc_applied[base]=0
        if 0<=tt<.1: d.xfrc_applied[base,0]=push[0]; d.xfrc_applied[base,1]=push[1]
        for _ in range(sub): mujoco.mj_step(m,d)
        for jn,a_ in act.items(): tq[jn].append(d.actuator_force[a_])
        tilt.append(max(abs(roll),abs(pitch))); err+=abs(ex)+abs(ey)
        if d.qpos[2]<.75*ref[0,2] or tilt[-1]>.8 or not np.isfinite(d.qpos[2]): fell=round(i*DT,2); break
        if render and i%10==0: cam.lookat[:]=[d.qpos[0],d.qpos[1],.62]; ren.update_scene(d,cam); frames.append(ren.render().copy())
    o={'fell_s':fell,'of_s':round(n*DT,1),'travel_m':round(float(d.qpos[0]-ref[0,0]),2),'planned_m':round(float(ref[-1,0]-ref[0,0]),2),'drift_y_mm':round(float((d.qpos[1]-ref[0,1])*1000)),'max_tilt_deg':round(math.degrees(max(tilt)),1),'step_adj_mm':round(big*1000)}
    o['torque_peak_rms_limit']={j:(round(float(np.abs(v[60:]).max()),1),round(float(np.sqrt(np.mean(np.square(v[60:])))),1),round(float(m.actuator_forcerange[act[j],1]))) for j,v in tq.items() if j.startswith(('hip','knee','ankle','waist')) and 'right' not in j and len(v)>61}
    score=(len(tilt)*DT)-2*max(tilt)-err/len(tilt)*8-abs(o['drift_y_mm'])/1000
    if render:
        from PIL import Image
        ims=[Image.fromarray(f) for f in frames]; Image.fromarray(np.hstack([f[:,250:710] for f in frames[20::max(1,len(frames)//7)]][:6])).save(render+'.png'); ims[0].save(render+'.gif',save_all=True,append_images=ims[1:],duration=50,loop=0)
    return score,o
PH=float(os.environ.get('PH','6.35'))
CASES=[(0,0),(100,0),(-100,0),(0,100),(0,-100)]
F0=m.actuator_forcerange.copy();FR0=m.geom_friction[:,0].copy()
def one(a):
    s=[sim(a)[0]]
    if s[0]<9: return (s[0],list(map(float,a)))
    s+=[sim(a,push=p)[0] for p in CASES[1:]]; return (9+sum(s)/5,list(map(float,a)))
if __name__=='__main__':
    print('mass',round(float(mass),1),'com',round(float(zc),3),'ik_mm',round(worst*1000,2),'limit_excess_deg',round(math.degrees(max(lim,0)),1),'speed',round(STEP/TS,2),flush=True)
    if MODE=='search':
        import multiprocessing as mp,time
        rng=np.random.default_rng(0); lo=np.array([0,0,0,0,0,0,0]);hi=np.array([2.5,1.,.12,1.2,.12,.35,1.1]); T0=time.time(); best=[]
        with mp.get_context('fork').Pool(6) as p:
            pop=[rng.uniform(lo,hi) for _ in range(48)]
            while time.time()-T0<float(os.environ.get('BUDGET','60')):
                best+=p.map(one,pop); best.sort(key=lambda x:-x[0]); best=best[:8]; mu=np.array([b[1] for b in best[:6]])
                pop=[np.clip(mu[rng.integers(6)]+rng.normal(size=7)*(mu.std(0)+.04*(hi-lo)),lo,hi) for _ in range(36)]
        json.dump(best[0][1],open(OUT+'.json','w')); print(best[0]); print(json.dumps(sim(best[0][1])[1]))
    else:
        G=json.load(open(OUT+'.json')); print('nominal',json.dumps(sim(G)[1]))
        import multiprocessing as mp
        jobs=[(f'{N_}N {nm_}',dict(push=(x*N_,y*N_))) for N_ in (100,150,200,300) for nm_,x,y in (('fwd',1,0),('back',-1,0),('left',0,1),('right',0,-1))]+[('grip x0.5',dict(fr=.5)),('grip x0.35',dict(fr=.35)),('rated torque',dict(sc=.5)),('no stepping',dict(step=False))]
        global run1
        def run1(a): return a[0],sim(G,**a[1])[1]
        with mp.get_context('fork').Pool(6) as p:
            for lab,o in p.map(run1,jobs): print(lab,'| fell',o['fell_s'],'tilt',o['max_tilt_deg'],'adj',o['step_adj_mm'],'travel',o['travel_m'],'drift',o['drift_y_mm'])
        if 'render' in sys.argv: sim(G,render=OUT)
