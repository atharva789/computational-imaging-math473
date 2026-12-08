"""Audit saved trajectories and rebuild a concise, versioned deblurring report."""
from pathlib import Path
import json, csv, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from deblur import mse, snr_db, fft_inverse_noiseless
import build_report

ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':10,'figure.dpi':160})

def save_figure(fig,name):
    fig.tight_layout()
    fig.savefig(ROOT/'figures'/f'{name}.png',facecolor='white')
    plt.close(fig)


def image_panels(name,images,titles,columns=2,crop=None):
    rows=int(np.ceil(len(images)/columns))
    fig,axes=plt.subplots(rows,columns,figsize=(4*columns,3.9*rows),squeeze=False)
    for ax,u,title in zip(axes.flat,images,titles):
        ax.imshow(u if crop is None else u[crop],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        ax.set_title(title);ax.axis('off')
    for ax in list(axes.flat)[len(images):]:ax.axis('off')
    save_figure(fig,name)


def run():
    build_report.run()  # Rebuild the complete parameter ledger from saved data.
    gt=np.load(ROOT/'data/camera_ground_truth.npy');b=np.load(ROOT/'data/camera_blurred.npy');H=np.load(ROOT/'data/blur_transfer.npy')
    # Display control only; the TV/TGV algorithms still receive the original b.
    aligned=np.roll(b,(-7,-7),axis=(0,1))
    inverse=fft_inverse_noiseless(b,H)
    histories={m:np.loadtxt(ROOT/'data'/f'camera_{m}_extended_history.csv',delimiter=',',skiprows=1) for m in ('tv','tgv')}
    final={m:np.load(ROOT/'data'/f'camera_{m}_extended_iteration_30000.npy') for m in ('tv','tgv')}
    summary={'version':'v2','noise_std':0,'shift_control_pixels':[-7,-7],
             'raw_blur':{'mse':mse(gt,b),'snr_db':snr_db(gt,b)},
             'aligned_blur':{'mse':mse(gt,aligned),'snr_db':snr_db(gt,aligned)},
             'noiseless_inverse':{'mse':mse(gt,inverse),'snr_db':snr_db(gt,inverse),'min_abs_H':float(np.abs(H).min())}}
    for method,h in histories.items():
        assert np.all(np.diff(h[:,1])<=0), f'{method} tuned MSE changed direction'
        assert np.all(np.diff(h[:,2])>=0), f'{method} tuned SNR changed direction'
        assert np.isclose(h[-1,1],mse(gt,final[method]))
        assert np.isclose(h[-1,2],snr_db(gt,final[method]))
        assert np.allclose(h[:,2],10*np.log10(np.mean(gt**2)/h[:,1]))
        summary[method]={'iterations':int(h[-1,0]),'mse':mse(gt,final[method]),'snr_db':snr_db(gt,final[method]),
                         'mse_increases':int(np.sum(np.diff(h[:,1])>0)),'snr_decreases':int(np.sum(np.diff(h[:,2])<0))}
    for name,u in [('camera_aligned_blur_v2',aligned),('camera_noiseless_inverse_v2',inverse),
                   ('camera_tv_final_v2',final['tv']),('camera_tgv_final_v2',final['tgv'])]:
        np.save(ROOT/'data'/f'{name}.npy',u)
        plt.imsave(ROOT/'images'/f'{name}.png',u,cmap='gray',vmin=0,vmax=1)
    title=lambda name,u:name+f'\nMSE {mse(gt,u):.4g}; SNR {snr_db(gt,u):.2f} dB'
    image_panels('observation_controls_v2',[gt,b,aligned],[title('Clean reference',gt) if False else 'Clean reference',
        title('Raw observation b',b),title('Known shift removed (control)',aligned)],columns=3)
    images=[gt,aligned,final['tv'],final['tgv']]
    titles=['Clean reference',title('Blur: known shift removed',aligned),title('Tuned TV: 30,000 iterations',final['tv']),title('Tuned TGV: 30,000 iterations',final['tgv'])]
    image_panels('final_deblurring_comparison_v2',images,titles)
    image_panels('final_edge_crops_v2',images,titles,crop=np.s_[35:90,20:80])
    for method,h in histories.items():
        base=np.loadtxt(ROOT/'data'/f'camera_{method}_baseline_history.csv',delimiter=',',skiprows=1)
        fig,axes=plt.subplots(1,2,figsize=(11,3.7))
        for ax,col,metric in [(axes[0],2,'snr'),(axes[1],1,'mse')]:
            ax.plot(h[:,0],h[:,col],label='Tuned reconstruction',color='tab:blue',lw=2)
            ax.plot(base[:,0],base[:,col],label='Untuned baseline (oversmoothed)',color='tab:orange',lw=1.2,ls='--')
            ax.axhline(summary['aligned_blur']['snr_db' if metric=='snr' else 'mse'],color='gray',ls=':',label='Shift-corrected blur control')
            ax.set(xlabel='Iteration',ylabel='SNR (dB): higher is better' if metric=='snr' else 'MSE: lower is better',title=f'{method.upper()} {metric.upper()}')
            if metric=='mse':ax.set_yscale('log')
            ax.grid(alpha=.25);ax.legend(fontsize=8)
            ax.annotate(f'Final: {h[-1,col]:.5g}',xy=(h[-1,0],h[-1,col]),xytext=(-85,-25 if metric=='snr' else 18),textcoords='offset points')
        save_figure(fig,f'{method}_quality_curves_v2')
        # Standalone exports of both requested metrics, with the same directions.
        for metric,col in [('snr',2),('mse',1)]:
            fig,ax=plt.subplots(figsize=(7,3.7));ax.plot(h[:,0],h[:,col],color='tab:blue')
            ax.set(xlabel='Iteration',ylabel='SNR (dB): higher is better' if metric=='snr' else 'MSE: lower is better',title=f'Tuned {method.upper()}: 30,000 iterations')
            if metric=='mse':ax.set_yscale('log')
            ax.grid(alpha=.25);save_figure(fig,f'{method}_{metric}_iterations_v2')
        checkpoints=[3000,6000,12000,30000]
        frames=[np.load(ROOT/'data'/f'camera_{method}_extended_iteration_{k:05d}.npy') for k in checkpoints]
        image_panels(f'{method}_chronological_reconstructions_v2',frames,[title(f'k = {k:,}',u) for k,u in zip(checkpoints,frames)],columns=4)
    ramp=np.load(ROOT/'data/ramp_ground_truth.npy');fig,axes=plt.subplots(1,2,figsize=(10,3.5));x=np.arange(25,100)
    for ax,stage in zip(axes,['baseline','tuned']):
        ax.axhline(.5/127,color='black',label='True ramp slope')
        for method in ('tv','tgv'):
            u=np.load(ROOT/'data'/f'ramp_{method}_{stage}.npy')
            ax.plot(x,(np.roll(u,-1,axis=1)-u)[30,25:100],label=method.upper())
        ax.set(title=f'{stage.capitalize()} comparison',xlabel='Column',ylabel='Horizontal slope');ax.legend();ax.grid(alpha=.25)
    save_figure(fig,'staircasing_short_comparison_v2')
    rows=list(csv.DictReader(open(ROOT/'data/all_trials.csv')))
    chosen={m:next(r for r in rows if r['name']==f'camera_{m}_tuned') for m in ('tv','tgv')}
    (ROOT/'data/quality_audit_v2.json').write_text(json.dumps(summary,indent=2))
    write_results(summary,chosen)
    update_sources()


def write_results(s,chosen):
    sci=build_report.sci;fig=build_report.figure
    text=r'''\section{Results}
\subsection{Deblurring quality and metric directions}
MSE measures reconstruction error, so lower is better. Reconstruction SNR compares the fixed clean-image energy with that error, so higher is better. On this image,
\[
\mathrm{SNR}(u)=10\log_{10}\bigl(\operatorname{mean}(u_{\rm true}^2)/\mathrm{MSE}(u)\bigr).
\]
Thus falling MSE means rising SNR; requiring both to fall would reverse the meaning of SNR. The complete tuned histories show no MSE increases or SNR decreases through 30,000 iterations.

The unshifted reference PSF introduces a known seven-pixel circular shift. The shift-corrected blur is a display and evaluation control computed from the known PSF center; both algorithms still receive the original observation. Comparing against this control separates deblurring improvement from shift correction.
'''
    text+=r'\begin{table}[H]\centering\small\begin{tabular}{lrrr}\toprule Setting & Iterations & MSE & SNR (dB)\\\midrule'+'\n'
    for key,name,k in [('raw_blur','Raw blurred observation','---'),('aligned_blur','Shift-corrected blur control','---'),('tv','Tuned TV','30,000'),('tgv','Tuned TGV','30,000')]:
        text+=f"{name} & {k} & {sci(s[key]['mse'])} & {s[key]['snr_db']:.3f} \\\\\n"
    text+=r'\bottomrule\end{tabular}\caption{Final deblurring results. MSE is in squared intensity units. All images use the same clean reference.}\end{table}'+'\n'
    text+=fig('final_deblurring_comparison_v2','Final tuned reconstructions at 30,000 iterations, compared with the clean image and shift-corrected blur. Common intensity limits and nearest-neighbor display are used; no sharpening or contrast adjustment is applied.','fig:finalv2')
    text+=r'''\paragraph{Why some earlier panels looked smoother.}
The untuned $\lambda=0.01$ settings suppress detail strongly and are diagnostic baselines, not the selected outcomes. Intermediate iterates also have less recovered detail than the final tuned images. The chronological panels below run left to right; the successful tuned reconstructions are the final panels. Reconstructions remain softer than the clean image because positive regularization penalizes detail and the iteration budget is finite.

\paragraph{Noiseless inversion control.}
For this exact zero-noise simulation, every Fourier transfer value is nonzero. Direct division $\hat u=\hat b/H$ therefore provides a diagnostic unregularized inverse. It recovers the clean image to roundoff (MSE '''+sci(s['noiseless_inverse']['mse'])+r'''). This confirms the forward operator and shows that regularization is not necessary to invert this particular noiseless observation. TV/TGV here demonstrate the behavior and bias of the specified regularized objectives; these measurements do not establish a practical advantage over unregularized inversion on noisy data.
'''
    for method in ('tv','tgv'):
        text+=f"\\subsection{{{method.upper()} iteration curves}}\n"
        text+=fig(f'{method}_quality_curves_v2',f'{method.upper()} SNR rises and MSE falls for the selected parameters. The dashed line is the untuned, oversmoothed baseline; its shorter horizon is labeled. The dotted line is the shift-corrected blur control.','fig:'+method+'v2curves')
        text+=f"The tuned {method.upper()} endpoint has SNR {s[method]['snr_db']:.3f} dB and MSE {sci(s[method]['mse'])}. Early iterations recover broad structure; later changes recover additional detail more slowly. The minimum measured MSE is still at iteration 30,000, so this is the best within the measured horizon rather than a proven optimal stopping time. Relative changes below $10^{{-6}}$ are practical diagnostics, not exact optimality certificates.\n"
        text+=fig(f'{method}_chronological_reconstructions_v2',f'{method.upper()} checkpoints ordered left to right: 3,000, 6,000, 12,000, and 30,000 iterations. Each label reports its actual MSE and SNR.','fig:'+method+'v2frames')
    text+=r'\subsection{Brief TV--TGV and staircasing comparison}'+'\n'
    improvement=100*(1-s['tgv']['mse']/s['tv']['mse'])
    text+=f"At 6,000 iterations the tuned methods nearly tie; at the common 30,000-iteration horizon, TGV has {improvement:.1f}\\% lower MSE than TV. The final crops show recovered face, camera and tripod structure, while some fine texture remains lost in both methods. These weights were selected at 6,000 iterations and then continued, not re-optimized at the longer horizon.\n"
    text+=fig('final_edge_crops_v2','Matched final crops of the clean image, shift-corrected blur, TV and TGV. Lower error does not imply perfect recovery of all texture.','fig:v2crops')
    text+=r'''\paragraph{Baseline comparison.}
With untuned weights, TV produces uneven or flattened slopes; TGV follows smooth shading more continuously, but its strong regularization also softens edges. Smooth appearance alone is not evidence of better deblurring.
\paragraph{Tuned comparison.}
On the controlled ramp, the tuned TGV slope closely follows the known constant slope, whereas TV retains local slope jumps. This supports reduced interior staircasing in that test. It does not demonstrate complete removal on natural photographs or at periodic boundaries. The comparison uses camera-selected weights transferred to the ramp without retuning.
'''
    text+=fig('staircasing_short_comparison_v2','One focused staircasing diagnostic: horizontal slopes on ramp row 30, with baseline and tuned settings shown separately.','fig:v2stairs')
    text+=r'''\subsection{Verification and limits}
Sixteen numerical test cases check the adjoints, tensor convention, proximal equations, supplied updates, weight mapping, coupled step-size condition, input validation, and noiseless inverse control. The selected TGV endpoint is reproduced exactly through the direct-weight interface. The quality audit independently recomputes image metrics and checks their directions over all 30,000 steps.

Ground truth is used for parameter selection, so this is an oracle study on one photograph and one ramp. The observation has no added noise. The extra TV grid trials create unequal search budgets. The results support the reported finite-horizon comparisons, not universal superiority or a requirement that every arbitrary regularization setting become sharper.
'''
    (ROOT/'sections/results.tex').write_text(text)


def update_sources():
    p=ROOT/'sections/methods.tex';text=p.read_text()
    if '\\fig{observation_controls_v2.png}' not in text:
        text=text.replace('The secondary diagnostic is',build_report.figure('observation_controls_v2','Clean reference, raw observation and the known-shift control. The original observation is the solver input.','fig:observationsv2')+'\nThe secondary diagnostic is')
    text=text.replace('then \\texttt{python code/build\\_report.py}','then \\texttt{python code/build\\_report\\_v2.py}')
    p.write_text(text)
    appendix=ROOT/'sections/appendix.tex';text=appendix.read_text()
    text=text.replace('The following panels document every screening reconstruction rather than only successful candidates.','The following panels document all screening trials, including deliberately oversmoothed poor settings. They are parameter diagnostics and are not the selected final outputs.')
    appendix.write_text(text)
    title=ROOT/'main.tex';text=title.read_text().replace('\\title{Image Deblurring with Total Variation and Total Generalized Variation}','\\title{Image Deblurring with Total Variation and Total Generalized Variation\\\\\\large Version 2}')
    title.write_text(text)
    abstract=ROOT/'sections/abstract.tex';text=abstract.read_text().replace('These results distinguish local staircasing reduction from global accuracy and are limited to the stated images, blur, and oracle tuning procedure.','Higher SNR and lower MSE indicate improvement. A direct noiseless FFT inverse recovers the reference to roundoff, so the remaining TV/TGV softness is regularization bias rather than evidence that the deblurring direction is reversed. Results are limited to the stated images, blur and oracle tuning procedure.')
    abstract.write_text(text)
    def expand(s):
        return re.sub(r'\\input\{(sections/[^}]+)\}',lambda m:expand((ROOT/(m[1]+'.tex')).read_text()),s)
    complete=expand(title.read_text())
    (ROOT/'report_v2_2026-10-12.tex').write_text(complete)
    remote=complete.replace('{figures/#1}','{upload_bundle/figures/#1}').replace('\\lstinputlisting{code/','\\lstinputlisting{upload_bundle/code/').replace('\\lstinputlisting{tests/','\\lstinputlisting{upload_bundle/tests/')
    (ROOT/'overleaf_main.tex').write_text(remote)


if __name__=='__main__':run()
