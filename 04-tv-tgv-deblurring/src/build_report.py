"""Generate LaTeX tables and discussion strictly from recorded results."""
from pathlib import Path
import csv,json
ROOT=Path(__file__).resolve().parents[1]

def sci(x):
    a,e=f'{float(x):.3e}'.split('e'); return r'$'+a+r'\times10^{'+str(int(e))+'}$'
def figure(name,caption,label): return '\\fig{'+name+'.png}{'+caption+'}{'+label+'}\n'

def run():
    rows=list(csv.DictReader(open(ROOT/'data/all_trials.csv'))); meta=json.loads((ROOT/'data/metadata.json').read_text()); ext=json.loads((ROOT/'data/extended_summary.json').read_text())
    selected={r['name']:r for r in rows}; get=lambda m,s:selected[f'camera_{m}_{s}']
    env=f"The recorded environment is Python {meta['python']}, NumPy {meta['numpy']}, SciPy {meta['scipy']}, and Matplotlib {meta['matplotlib']}, on {meta['hardware']} ({meta['platform'].split('-')[0]}). Pinned dependencies are supplied in \\texttt{{requirements.txt}}. Runtime includes per-iteration metric/objective logging and snapshot copies, but excludes plotting; it is a single-run observation rather than a benchmark.\n"
    (ROOT/'sections/environment.tex').write_text(env)
    table=r'\begin{table}[H]\centering\small\begin{tabular}{lrrrrr}\toprule Setting & $\lambda$ & $a_0$ & MSE & SNR (dB) & Time (s)\\\midrule'+'\n'
    table+=f"Blurred & --- & --- & {sci(meta['blur_mse'])} & {meta['blur_snr']:.3f} & --- \\\\\n"
    for m,s in [('tv','baseline'),('tgv','baseline'),('tv','tuned'),('tgv','tuned')]:
        r=get(m,s); table+=f"{m.upper()} {s} & {sci(r['lam'])} & "+(f"{float(r['alpha0']):.4f}" if m=='tgv' else '---')+f" & {sci(r['mse'])} & {float(r['snr_db']):.3f} & {float(r['seconds']):.2f} \\\\\n"
    table+=r'\bottomrule\end{tabular}\caption{Primary camera comparison at 6,000 iterations. TGV uses $a_1=1$. Baselines and tuned weights are distinct.}\label{tab:primary}\end{table}'+'\n'
    text=r'\section{Results}\subsection{Quantitative overview}'+'\n'+table
    text+=figure('camera_baseline_tuned_comparison','Matched full images on a common intensity scale. The observation includes the reference kernel shift. All reconstructions use its exact adjoint.','fig:comparison')
    for method in ('tv','tgv'):
        base=get(method,'baseline'); tuned=get(method,'tuned'); ex=ext[method]
        reduction=100*(1-float(tuned['mse'])/float(base['mse']))
        text+=f"\\subsection{{{method.upper()}: SNR and MSE over iterations}}\n"
        text+=figure(f'camera_{method}_snr_iterations',f'{method.upper()} reconstruction SNR. Thin curves show all screening trials; thick curves show baseline and selected trajectories. The dashed marker is the best measured tuned iterate within 6,000 iterations.','fig:'+method+'snr')
        text+=f"The baseline reaches {float(base['snr_db']):.3f} dB at 6,000 iterations; tuning raises this to {float(tuned['snr_db']):.3f} dB. The early rise reflects recovery of broad structure from the shifted, blurred initialization. Later gains are slower as the algorithm reconstructs weaker spatial frequencies. Thin curves include deliberately poor weights, so a stable trajectory alone does not indicate good reconstruction.\n"
        text+=figure(f'camera_{method}_mse_iterations',f'{method.upper()} MSE on a logarithmic vertical scale. MSE is in squared intensity units, not dB.','fig:'+method+'mse')
        text+=f"Tuning reduces terminal MSE by {reduction:.1f}\\% relative to this method's baseline. The baseline's minimum occurs at iteration {base['best_iteration']} with MSE {sci(base['best_mse'])}, whereas its final MSE is {sci(base['mse'])}. This interior minimum shows that minimizing the regularized objective longer can slightly worsen error to the clean image. It is not a failure of convex optimization: the regularized minimizer need not minimize ground-truth error.\n"
        text+=figure(f'camera_{method}_baseline_best_images',f'{method.upper()} baseline: images before, at, and after the measured MSE-optimal iterate, with the terminal image at 6,000 iterations. These are oracle checkpoints, not an automatic stopping rule.','fig:'+method+'basebest')
        text+=figure(f'camera_{method}_iteration_comparison',f'{method.upper()} selected parameters: intermediate and best measured 6,000-iteration images. Since the best is at the cap, it is not a proven finite optimal iteration.','fig:'+method+'iters')
        text+=figure(f'camera_{method}_convergence',f'{method.upper()} objective and relative primal-change diagnostics. TGV change includes both image and slope field. Objective scales differ across parameter settings.','fig:'+method+'conv')
        text+=f"At 6,000 iterations, the baseline relative change is {sci(base['relative_change'])}, while the selected run is still at {sci(tuned['relative_change'])}. Thus the baseline has much smaller updates, but the selected run gives better reconstruction. Relative change does not certify a primal--dual gap.\n"
        text+=figure(f'camera_{method}_extended_metrics',f'{method.upper()} continuation to 30,000 iterations at the selected 6,000-iteration weights.','fig:'+method+'extended')
        text+=f"The extended run first crosses the diagnostic relative-change threshold $10^{{-6}}$ at iteration {ex['first_change_below_1e6']}; its final change is {sci(ex['relative_change'])}. At 30,000 iterations it reaches {ex['final_snr']:.3f} dB and MSE {sci(ex['final_mse'])}. The minimum remains at the cap ({ex['best_iteration']}); no observed post-optimum deterioration should be invented for this trajectory. The images include checkpoints before the threshold and after it, illustrating a practically stabilized reconstruction. A first threshold crossing is not a rigorous convergence certificate.\n"
        text+=figure(f'camera_{method}_extended_images',f'{method.upper()} selected reconstruction at 3,000, 6,000, 12,000 and 30,000 iterations. The 12,000 image precedes the diagnostic threshold crossing; 30,000 follows it.','fig:'+method+'lateimages')
    text+=r'\subsection{Staircasing: baseline comparison}'+'\n'
    text+=f"At equal baseline $\\lambda=0.01$, TV achieves {float(get('tv','baseline')['snr_db']):.3f} dB, compared with TGV's {float(get('tgv','baseline')['snr_db']):.3f} dB. TV shows broad intensity plateaus in the sky and coat; TGV produces smoother shading, but its baseline also softens boundaries and loses detail. Avoiding plateaus is not sufficient to improve global image accuracy. Equal $\\lambda$ does not match the effective bias of two different regularizers.\n"
    text+=figure('camera_smooth_crop','Matched sky crops: rows 5--34, columns 70--119. Each panel has the same intensity range and nearest-neighbor display.','fig:smooth')
    text+=figure('camera_edge_crop','Matched person/camera boundary crops: rows 35--89, columns 20--79. Strong baseline TGV regularization sacrifices edge detail.','fig:edges')
    text+=r'\subsection{Staircasing: tuned comparison}'+'\n'
    delta=float(get('tgv','tuned')['mse'])/float(get('tv','tuned')['mse'])-1
    late=100*(1-ext['tgv']['final_mse']/ext['tv']['final_mse'])
    text+=f"At 6,000 iterations, tuned TV and TGV nearly tie in SNR; TGV's MSE is {100*delta:.2f}\\% higher. The camera data at that horizon do not support a global TGV advantage. Both tuned reconstructions recover more face, camera and tripod structure than their baselines, although fine texture remains lost. TGV has smoother local shading, while TV retains a greater tendency to uneven slopes and patch boundaries. In the extended, equal 30,000-iteration comparison, the fixed TGV weights yield {late:.1f}\\% lower MSE than TV, with SNR {ext['tgv']['final_snr']:.3f} versus {ext['tv']['final_snr']:.3f} dB. This change in ranking demonstrates the importance of adequate iteration budgets. It is a continuation check for the selected weights, not a fresh search over every candidate at 30,000 iterations.\n"
    text+=figure('camera_line_profiles','Camera line profiles in a sky region and across boundaries. Profiles clarify local bias but do not isolate staircasing from all natural texture.','fig:profiles')
    text+=r'\paragraph{Controlled ramp evidence.} The ramp provides a known nonzero slope, allowing us to separate slope artifacts from genuine texture. We report the RMSE of horizontal slope relative to $0.5/127$, and the fraction of diagnostic pixels with $|D_xu|<0.1(0.5/127)$. The latter counts nearly flat pixels; it does not measure every possible staircase artifact.'+'\n'
    text+=r'\begin{table}[H]\centering\begin{tabular}{lrrr}\toprule Transferred setting & Slope RMSE & Nearly-flat fraction & Mean $|D_xD_xu|$\\\midrule'+'\n'
    rm=meta['ramp_metrics']
    for key in ('tv_baseline','tgv_baseline','tv_tuned','tgv_tuned'):
        m=rm[key]; text+=key.replace('_',' ').upper()+f" & {sci(m['slope_rmse'])} & {100*m['flat_fraction']:.3f}\\% & {sci(m['slope_curvature'])} \\\\\n"
    text+=r'\bottomrule\end{tabular}\caption{Interior ramp diagnostics at 6,000 iterations, using camera-selected weights without retuning.}\label{tab:ramp}\end{table}'+'\n'
    pct=100*(1-rm['tgv_tuned']['slope_rmse']/rm['tv_tuned']['slope_rmse'])
    text+=f"Baseline TGV already lowers slope error relative to baseline TV. With camera-selected weights, TGV lowers slope RMSE by {pct:.3f}\\% relative to tuned TV in the diagnostic region. Its nearly-flat fraction is zero at the declared threshold, compared with {100*rm['tv_tuned']['flat_fraction']:.3f}\\% for TV. The slope profiles show that TV's error also takes the form of slope oscillations and concentrated jumps, so the nearly-flat percentage alone understates the difference. TV tuning improves the photograph's global MSE but worsens this transferred ramp slope metric compared with baseline TV. Therefore global tuning and staircasing reduction are not interchangeable goals. The evidence supports a large reduction of these measured interior ramp artifacts, not their universal elimination on natural images or at periodic boundaries.\n"
    text+=figure('ramp_comparison','Controlled affine ramp and rectangle with reference blur and transferred baseline/tuned settings.','fig:ramp')
    text+=figure('ramp_staircasing_profiles','Ramp row 30 intensity and horizontal slopes. True horizontal slope is constant; TGV follows it much more closely in the selected interior.','fig:rampprofile')
    text+=r'\subsection{Verification and limitations}'+'\n'
    cross=selected['camera_tv_fft_crosscheck']
    text+=f"The alternate FFT-proximal TV splitting reaches {float(cross['snr_db']):.3f} dB at 6,000 iterations, with RMS difference {sci(meta['tv_splitting_rms_difference'])} from the reference TV iterate. This is a finite-iteration comparison, not proof that the two iterates have converged to the same minimizer. Sixteen numerical test cases verify adjoint identities, the FFT proximal normal equation, first-step agreement with both specified update rules, constant-image fixed points, reproducible search settings, direct-weight versus factored-weight equivalence, multi-iteration agreement with an independent full-tensor implementation, the coupled operator norm and step-size condition, and rejection of invalid weights or iteration settings.\n"
    text+=r'Conclusions are limited to one resized natural image, one constructed ramp, one known severe blur, and zero added noise. The clean camera image is used for both tuning and assessment, creating optimistic selection bias. The search is finite, and its best candidate is not a globally optimal hyperparameter configuration. Relative primal changes and objective trends are useful diagnostics but are not rigorous optimality certificates. No claim about general noise suppression, unseen images, or complete elimination of staircasing follows from these measurements.'+'\n'
    (ROOT/'sections/results.tex').write_text(text)
    trials=r'\section{Complete hyperparameter ledger}'+'\n'+r'Every screening, refinement, baseline, selected, transfer and cross-check run is listed below. TV has no $a_0$; the zero in its CSV column is a bookkeeping placeholder. All runs use $\theta=1$ and disabled early stopping. TV steps are .33, paper TV steps are $.99/\sqrt8$, and TGV steps are $.99/\sqrt{(17+\sqrt{33})/2}$. The extended runs use unchanged selected parameters and 30,000 iterations; their endpoints are discussed in the Results.'+'\n'
    trials+=r'\scriptsize\begin{longtable}{llrrrrrr}\toprule Run & Stage & $\lambda$ & $a_1$ & $a_0$ & Iter. & MSE & SNR\\\midrule\endhead'+'\n'
    for r in rows:
        short=r['name'].replace('camera_','c_').replace('baseline','base').replace('refined','ref').replace('iteration','iter').replace('_',r'\_')
        trials+=f"{short} & {r['stage'].replace('_',r'\_')} & {float(r['lam']):.6g} & {r['alpha1']} & {float(r['alpha0']):.6g} & {r['iterations']} & {float(r['mse']):.5g} & {float(r['snr_db']):.3f} \\\\\n"
    trials+=r'\bottomrule\end{longtable}\normalsize'+'\n'
    (ROOT/'sections/trials.tex').write_text(trials)
    appendix=r'''\section{Code}
The code listings below are the exact supplied project files. The image is already bundled, so reproducing the experiment requires no image download. Install \texttt{requirements.txt} before running. The supplied reference code's obsolete unused \texttt{scipy.misc} import is omitted; finite differences, kernel construction, FFT blur, and main TV updates are retained.
\subsection{Numerical operators, TV, TGV, and tuning}
\lstinputlisting{code/deblur.py}
\subsection{Experiment and figure generation}
\lstinputlisting{code/run_experiment.py}
\subsection{Extended trajectories and temporal images}
\lstinputlisting{code/extended_checks.py}
\subsection{Supplementary code files}
Supporting files are supplied separately:
\begin{itemize}
\item Report generation: \path{code/build_report.py} and \path{code/build_report_v2.py}.
\item Numerical verification: \path{tests/test_numerics.py}.
\end{itemize}
The complete numerical solvers, hyperparameter search, experiment and continuation code are printed above; the report templates are not repeated.
\clearpage
\input{sections/trials}
\section{Additional images}
All standalone blurred and reconstructed PNG files are in \texttt{images/}; their full-precision arrays are in \texttt{data/}. The main text includes the selected reconstructions, matched crops, and temporal images. The following panels document every screening reconstruction rather than only successful candidates.
'''
    appendix+=figure('camera_tv_all_trials','All 23 TV screening reconstructions at 2,000 iterations, in trial order.','fig:tvall')
    appendix+=figure('camera_tgv_all_trials','All 16 TGV screening reconstructions at 2,000 iterations, in trial order.','fig:tgvall')
    (ROOT/'sections/appendix.tex').write_text(appendix)
if __name__=='__main__':run()
