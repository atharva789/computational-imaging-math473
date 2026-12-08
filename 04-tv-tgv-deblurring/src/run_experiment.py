"""Reproduce trials, curves, raw arrays, image panels and report tables."""
from pathlib import Path
import csv, json, platform, hashlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy
from deblur import *
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':10,'figure.dpi':130})

def save_image(name,u):
    np.save(ROOT/'data'/f'{name}.npy',u)
    plt.imsave(ROOT/'images'/f'{name}.png',u,cmap='gray',vmin=0,vmax=1)

def panels(name,items,cols=3,crop=None):
    fig,axes=plt.subplots(int(np.ceil(len(items)/cols)),cols,figsize=(4*cols,3.6*int(np.ceil(len(items)/cols))),squeeze=False)
    for ax,(u,title) in zip(axes.flat,items):
        ax.imshow(u if crop is None else u[crop],cmap='gray',vmin=0,vmax=1,interpolation='nearest'); ax.set_title(title); ax.axis('off')
    for ax in list(axes.flat)[len(items):]: ax.axis('off')
    fig.tight_layout(); fig.savefig(ROOT/'figures'/f'{name}.png'); plt.close(fig)

def register(name,method,params,result,stage,gt,rows):
    h=result['history']; np.savetxt(ROOT/'data'/f'{name}_history.csv',h,delimiter=',',header='iteration,mse,snr_db,objective,relative_u_change,relative_joint_change',comments='')
    save_image(name,result['u'])
    rows.append(dict(name=name,method=method,stage=stage,**({'alpha1':1,'alpha0':0}|params),
        mse=float(h[-1,1]),snr_db=float(h[-1,2]),iterations=result['iterations'],seconds=result['seconds'],tau=result['tau'],sigma=result['sigma'],theta=1,
        L2=result['L2'],tol=0,relative_change=float(h[-1,5]),best_iteration=int(np.argmin(h[:,1])),best_mse=float(np.min(h[:,1]))))

def run():
    gt=np.asarray(Image.open(ROOT/'images/camera_original.png').resize((128,128),Image.Resampling.LANCZOS),dtype=float)/255
    H=blur_transfer(gt.shape); b=apply_A(gt,H) # Exactly the supplied observation, e=0.
    np.random.seed(0)
    save_image('camera_ground_truth',gt); save_image('camera_blurred',b); np.save(ROOT/'data/blur_transfer.npy',H)
    rows=[]; allruns={'tv':[],'tgv':[]}; final={}
    for method in ('tv','tgv'):
        fn=pdhg_tv_deblur if method=='tv' else pdhg_tgv_deblur
        baseparams={'lam':.01} if method=='tv' else {'lam':.01,'alpha1':1.,'alpha0':2.}
        base=fn(b,H,**baseparams,n_iter=6000,tol=0,gt=gt)
        register(f'camera_{method}_baseline',method,baseparams,base,'baseline',gt,rows); final[f'{method}_baseline']=base
        runs=random_search(method,b,H,gt,trials=16,n_iter=2000,seed=473)
        if method=='tv':
            for lam in [1e-4,1e-3,1e-2,1e-1,1.,10.,100.]:
                runs.append(dict(params={'lam':lam},result=fn(b,H,lam,n_iter=2000,tol=0,gt=gt),trial=len(runs)))
        for i,r in enumerate(runs):
            name=f'camera_{method}_trial_{i:02d}'; register(name,method,r['params'],r['result'],'search',gt,rows)
            print(name,r['params'],r['result']['history'][-1,1:3],flush=True)
        allruns[method]=runs
        # Refine top 3 at identical long horizon, then rank by terminal MSE.
        candidates=sorted(runs,key=lambda x:x['result']['history'][-1,1])[:3]; refined=[]
        for i,r in enumerate(candidates):
            result=fn(b,H,**r['params'],n_iter=6000,tol=0,gt=gt)
            register(f'camera_{method}_refined_{i}',method,r['params'],result,'refined',gt,rows)
            refined.append(dict(params=r['params'],result=result))
        winner=min(refined,key=lambda x:x['result']['history'][-1,1]); final[f'{method}_tuned']=winner['result']
        register(f'camera_{method}_tuned',method,winner['params'],winner['result'],'selected',gt,rows)
        # Separately rerun to capture exact oracle-best iterate and neighboring images.
        kstar=int(np.argmin(winner['result']['history'][:,1])); targets=sorted(set([max(1,kstar//2),max(1,kstar),min(6000,kstar+1000),6000]))
        snaps=winner['result']['snapshots']
        for k in targets:
            if k not in snaps: snaps[k]=fn(b,H,**winner['params'],n_iter=k,tol=0)['u']
            save_image(f'camera_{method}_iteration_{k:05d}',snaps[k])
        panels(f'camera_{method}_iteration_comparison',[(gt,'Ground truth'),(b,'Blurred')]+[(snaps[k],f'Iteration {k}\nMSE {mse(gt,snaps[k]):.4g}') for k in targets])
        for metric,col in [('snr',2),('mse',1)]:
            fig,ax=plt.subplots(figsize=(8,4))
            for r in runs:
                h=r['result']['history']; ax.plot(h[:,0],h[:,col],alpha=.35,lw=.7)
            for label,color in [('baseline','tab:orange'),('tuned','tab:blue')]:
                h=final[f'{method}_{label}']['history']; ax.plot(h[:,0],h[:,col],label=label,lw=2,color=color)
            ax.axvline(kstar,ls='--',color='black',label=f'Tuned oracle best k={kstar}')
            ax.set(xlabel='Iteration',ylabel='SNR (dB)' if metric=='snr' else 'MSE (intensity squared)'); ax.grid(alpha=.3); ax.legend()
            if metric=='mse': ax.set_yscale('log')
            fig.tight_layout(); fig.savefig(ROOT/'figures'/f'camera_{method}_{metric}_iterations.png'); plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for label in ('baseline','tuned'):
            h=final[f'{method}_{label}']['history']; axes[0].semilogy(h[:,0],h[:,3],label=label); axes[1].semilogy(h[1:,0],h[1:,5],label=label)
        axes[0].set(xlabel='Iteration',ylabel='Primal objective'); axes[1].set(xlabel='Iteration',ylabel='Relative primal change'); axes[1].axhline(1e-6,color='k',ls='--',label='Diagnostic 1e-6')
        for ax in axes: ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(ROOT/'figures'/f'camera_{method}_convergence.png'); plt.close(fig)
        panels(f'camera_{method}_all_trials',[(r['result']['u'],f"Trial {i}: lambda={r['params']['lam']:.3g}"+(f", ratio={r['params']['alpha0']:.2g}" if method=='tgv' else '')+f"\nSNR {r['result']['history'][-1,2]:.2f} dB") for i,r in enumerate(runs)],cols=4)
    items=[(gt,'Ground truth'),(b,f'Blurred\nSNR {snr_db(gt,b):.2f} dB')]+[(final[key]['u'],key.replace('_',' ').upper()+f"\nSNR {snr_db(gt,final[key]['u']):.2f} dB") for key in ('tv_baseline','tgv_baseline','tv_tuned','tgv_tuned')]
    panels('camera_baseline_tuned_comparison',items)
    panels('camera_smooth_crop',items,crop=np.s_[5:35,70:120])
    panels('camera_edge_crop',items,crop=np.s_[35:90,20:80])
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for row,(rr,cc,title) in enumerate([(20,slice(70,120),'Sky: row 20, columns 70:120'),(65,slice(10,110),'Edges: row 65, columns 10:110')]):
        for col,stage in enumerate(('baseline','tuned')):
            ax=axes[row,col]; x=np.arange(128)[cc]; ax.plot(x,gt[rr,cc],color='k',label='Truth')
            for method in ('tv','tgv'): ax.plot(x,final[f'{method}_{stage}']['u'][rr,cc],label=method.upper())
            ax.set(title=f'{stage}: {title}',xlabel='Column',ylabel='Intensity'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(ROOT/'figures/camera_line_profiles.png'); plt.close(fig)
    # Controlled affine ramp plus rectangular edge, with same blur and no noise.
    yy,xx=np.mgrid[:128,:128]; ramp=.15+.5*xx/127+.1*yy/127; ramp[45:85,45:85]+=.2; rb=apply_A(ramp,H)
    save_image('ramp_ground_truth',ramp); save_image('ramp_blurred',rb)
    ramp_results={}; ramp_metrics={}
    mask=np.zeros((128,128),bool); mask[20:40,25:100]=True
    for method in ('tv','tgv'):
        fn=pdhg_tv_deblur if method=='tv' else pdhg_tgv_deblur
        for stage in ('baseline','tuned'):
            params=next(r for r in rows if r['name']==f'camera_{method}_{stage}')
            kwargs={'lam':params['lam']}
            if method=='tgv': kwargs.update(alpha1=params['alpha1'],alpha0=params['alpha0'])
            result=fn(rb,H,**kwargs,n_iter=6000,tol=0,gt=ramp); key=f'{method}_{stage}'; ramp_results[key]=result
            register('ramp_'+key,method,kwargs,result,'ramp_transfer',ramp,rows)
            dx=Dx(result['u']); target=.5/127
            ramp_metrics[key]={'slope_rmse':float(np.sqrt(np.mean((dx[mask]-target)**2))),
                'flat_fraction':float(np.mean(np.abs(dx[mask])<.1*target)),
                'slope_curvature':float(np.mean(np.abs(Dx(dx)[mask])))}
    panels('ramp_comparison',[(ramp,'Ground truth'),(rb,'Blurred')]+[(ramp_results[k]['u'],k.replace('_',' ').upper()) for k in ('tv_baseline','tgv_baseline','tv_tuned','tgv_tuned')])
    fig,axes=plt.subplots(2,2,figsize=(11,6))
    for j,stage in enumerate(('baseline','tuned')):
        axes[0,j].plot(np.arange(20,110),ramp[30,20:110],color='k',label='Truth')
        axes[1,j].axhline(.5/127,color='k',label='True slope')
        for method in ('tv','tgv'):
            u=ramp_results[f'{method}_{stage}']['u']; axes[0,j].plot(np.arange(20,110),u[30,20:110],label=method.upper()); axes[1,j].plot(np.arange(20,110),Dx(u)[30,20:110],label=method.upper())
        axes[0,j].set(title=f'{stage}: ramp row 30',ylabel='Intensity'); axes[1,j].set(ylabel='Forward slope',xlabel='Column')
    for ax in axes.flat: ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(ROOT/'figures/ramp_staircasing_profiles.png'); plt.close(fig)
    # Check the paper TV FFT splitting against reference TV at the selected weight.
    lam=next(r['lam'] for r in rows if r['name']=='camera_tv_tuned')
    alt=pdhg_tv_prox_deblur(b,H,lam,n_iter=6000,tol=0,gt=gt)
    register('camera_tv_fft_crosscheck','tv_prox',dict(lam=lam),alt,'crosscheck',gt,rows)
    with open(ROOT/'data/all_trials.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    metadata={'shape':[128,128],'noise_std':0,'noise_seed':0,'tuning_seed':473,'psf_size':15,'psf_sigma':15,
        'source_url':'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/camera.png',
        'source_sha256':hashlib.sha256((ROOT/'images/camera_original.png').read_bytes()).hexdigest(),
        'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'platform':platform.platform(),
        'blur_snr':snr_db(gt,b),'blur_mse':mse(gt,b),'ramp_metrics':ramp_metrics,
        'tv_splitting_rms_difference':float(np.sqrt(np.mean((alt['u']-final['tv_tuned']['u'])**2)))}
    (ROOT/'data/metadata.json').write_text(json.dumps(metadata,indent=2))
    print('SELECTED',json.dumps([r for r in rows if r['stage'] in ('selected','baseline')],indent=2),flush=True)
    print('RAMP',ramp_metrics,flush=True)

if __name__=='__main__': run()
