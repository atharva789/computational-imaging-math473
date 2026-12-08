from run_experiment import *

def run():
    rows=list(csv.DictReader(open(ROOT/'data/all_trials.csv'))); gt=np.load(ROOT/'data/camera_ground_truth.npy'); b=np.load(ROOT/'data/camera_blurred.npy'); H=np.load(ROOT/'data/blur_transfer.npy'); summary={}
    for method in ('tv','tgv'):
        fn=pdhg_tv_deblur if method=='tv' else pdhg_tgv_deblur
        base=next(r for r in rows if r['name']==f'camera_{method}_baseline'); tuned=next(r for r in rows if r['name']==f'camera_{method}_tuned')
        params={'lam':float(tuned['lam'])}
        if method=='tgv': params.update(alpha1=1,alpha0=float(tuned['alpha0']))
        result=fn(b,H,**params,n_iter=30000,tol=0,gt=gt)
        h=result['history']; np.savetxt(ROOT/'data'/f'camera_{method}_extended_history.csv',h,delimiter=',',header='iteration,mse,snr_db,objective,relative_u_change,relative_joint_change',comments='')
        best=int(np.argmin(h[:,1])); targets=sorted(set([3000,6000,12000,30000,best]))
        items=[(gt,'Ground truth')]
        for k in targets:
            u=result['snapshots'].get(k)
            if u is None: u=fn(b,H,**params,n_iter=k,tol=0)['u']
            save_image(f'camera_{method}_extended_iteration_{k:05d}',u); items.append((u,f'k={k}; MSE={mse(gt,u):.5f}'))
        panels(f'camera_{method}_extended_images',items,cols=3)
        fig,axes=plt.subplots(1,2,figsize=(10,4)); axes[0].plot(h[:,0],h[:,2]); axes[0].set(ylabel='SNR (dB)',xlabel='Iteration'); axes[1].semilogy(h[:,0],h[:,1]); axes[1].set(ylabel='MSE',xlabel='Iteration')
        for ax in axes: ax.axvline(best,color='k',ls='--',label=f'Best measured k={best}'); ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(ROOT/'figures'/f'camera_{method}_extended_metrics.png'); plt.close(fig)
        bp={'lam':.01}
        if method=='tgv': bp.update(alpha1=1,alpha0=2)
        kb=int(base['best_iteration']); ks=[max(1,kb//2),kb,min(6000,kb+1500),6000]
        panels(f'camera_{method}_baseline_best_images',[(gt,'Ground truth'),(b,'Blurred')]+[(fn(b,H,**bp,n_iter=k,tol=0)['u'],f'Baseline k={k}') for k in ks])
        summary[method]={'best_iteration':best,'best_mse':float(h[best,1]),'final_mse':float(h[-1,1]),'final_snr':float(h[-1,2]),'relative_change':float(h[-1,5]),'seconds':result['seconds'],'first_change_below_1e6':next((int(i) for i in range(1,len(h)) if h[i,5]<1e-6),None)}
    (ROOT/'data/extended_summary.json').write_text(json.dumps(summary,indent=2)); print(summary)
if __name__=='__main__':run()
