"""Portable entry point. No licensed data or predictions are redistributed."""
from __future__ import annotations
import argparse, ast, csv, hashlib, importlib.metadata, json, os
from pathlib import Path
import runpy, shutil, subprocess, sys, time

PACKAGE=Path(__file__).resolve().parent


def resolve_path(value):
    path=Path(value).expanduser()
    return (PACKAGE/path).resolve() if not path.is_absolute() else path.resolve()


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def source_check():
    records=json.loads((PACKAGE/'provenance/source_manifest.json').read_text(encoding='utf-8'))
    for row in records:
        if sha(PACKAGE/row['destination'])!=row['packaged_sha256']:
            raise RuntimeError('PACKAGED_SOURCE_CHANGED:'+row['destination'])
    for path in PACKAGE.rglob('*.py'):
        if 'outputs' not in path.relative_to(PACKAGE).parts:
            ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path.relative_to(PACKAGE)))
    for relative in ['src/analysis/ols_adapter.py','src/legacy/repair_kernel.py',
                     'docs/00_AUTHORIZED_CORRECTION_PROTOCOL.md']:
        if not (PACKAGE/relative).is_file():raise RuntimeError('MISSING_OLS_BINDING_SOURCE:'+relative)
    ols=(PACKAGE/'src/analysis/05_ols_two_stage.py').read_text(encoding='utf-8')
    if "sha(BRANCH/'ols_adapter.py')" in ols:raise RuntimeError('OBSOLETE_OLS_SOURCE_PATH')
    return len(records)


def environment():
    names=['numpy','pandas','scipy','scikit-learn','statsmodels','xgboost','joblib','matplotlib']
    found={name:importlib.metadata.version(name) for name in names}
    expected={}
    for line in (PACKAGE/'requirements.txt').read_text().splitlines():
        if '==' in line and not line.startswith('#'):
            name,version=line.split('==');expected[name]=version
    return {'python':sys.version.split()[0], 'packages':found,
            'matches_recorded_packages':found==expected,
            'matches_recorded_python':sys.version.split()[0]=='3.14.6',
            'fresh_environment_install_tested':False}


def raw_inventory(raw):
    """Explicit inputs, including files silently optional in historical loaders.

    Exact reproduction treats EOL support and direct education as required;
    otherwise descriptions can change even with identical analytic counts.
    """
    base=Path('ELSA/01_SN5050_Full_Release/UKDA-5050-stata/stata/stata13_se')
    names=[Path('HRS/07_RAND_Longitudinal/randhrs1992_2022v1.dta'),
           Path('HRS/05_Harmonized_Core/H_HRS_d.dta'),
           Path('HRS/06_End_of_Life/GH_HRS_EOL_b.dta')]
    names += [Path(f'HRS/01_Core_Waves/ZIP/h{year%100:02d}core.zip') for year in range(2004,2022,2)]
    names += [base/name for name in ['gh_elsa_h.dta','wave_3_elsa_data_v4.dta',
        'h_elsa_eol_a2.dta','elsa_endoflife_w6archive.dta',
        'elsa_endoflife_hcap2_w10.dta','wave_11_elsa_eol_eul.dta']]
    for wave in range(1,10):
        candidates=sorted((raw/base).glob(f'wave_{wave}_*.dta'))
        preferred=[p for p in candidates if 'core' in p.name.lower()]
        names.append((preferred or candidates)[0].relative_to(raw) if candidates else base/f'wave_{wave}_MISSING.dta')
    return [{'relative_path':str(p).replace('\\','/'),'exists':(raw/p).is_file(),
             'bytes':(raw/p).stat().st_size if (raw/p).is_file() else None} for p in dict.fromkeys(names)]


def check_inputs(raw,hashes=False):
    rows=raw_inventory(raw)
    manifest=PACKAGE/'docs/INPUT_FILES.csv'
    if not manifest.exists():raise RuntimeError('RECORDED_INPUT_MANIFEST_MISSING')
    with manifest.open(encoding='utf-8-sig',newline='') as stream:
        expected={r['relative_path']:r for r in csv.DictReader(stream)}
    for row in rows:
        ref=expected.get(row['relative_path'])
        row['recorded_name_and_size_match']=bool(ref and row['exists'] and row['bytes']==int(ref['bytes']))
        if hashes and row['exists']:
            row['sha256']=sha(raw/row['relative_path'])
            row['recorded_sha256_match']=bool(ref and row['sha256']==ref['sha256'])
    exact_set=set(expected)=={r['relative_path'] for r in rows}
    valid=exact_set and all(r['recorded_name_and_size_match'] and (not hashes or r.get('recorded_sha256_match',False)) for r in rows)
    return {'files':rows,'all_required_present':all(r['exists'] for r in rows),
            'recorded_input_set_match':exact_set,'hashes_checked':hashes,'recorded_inputs_match':valid}


def subprocess_stage(script,env,*args):
    cmd=[sys.executable,'-B',str(PACKAGE/script),*args]
    print('STAGE='+script+' '+' '.join(args),flush=True)
    # Preserve safe stage progress, but do not log arbitrary raw-data exception
    # text/tracebacks. Subprocess output is retained only in local logs.
    result=subprocess.run(cmd,env=env,cwd=PACKAGE)
    if result.returncode:raise RuntimeError('STAGE_FAILED:'+script)


def ols_binding_sources():
    sources=['src/analysis/ols_adapter.py','src/analysis/04_ols_adapter_qa.py',
             'src/analysis/06_ols_synthetic_stability.py','src/legacy/repair_kernel.py']
    return [(PACKAGE/p).resolve() for p in sources]


def bind_ols(analysis):
    # Absolute source references also work when output and package reside on
    # different Windows drives. These bindings are private runtime outputs.
    paths=[str(p) for p in ols_binding_sources()]
    paths += ['qa/OLS_ADAPTER_QA_V2.json','qa/OLS_SYNTHETIC_STABILITY.json']
    write_json(analysis/'qa/OLS_VALIDATION_BINDING.json',{
        'hashes':{p:sha(analysis/p) for p in paths},
        'provenance':'Bound after this run numerical-equivalence and synthetic checks.',
        'coverage_certification':False})


def compare_tables(report,analysis):
    import numpy as np
    import pandas as pd
    records=[]
    for ref in sorted((PACKAGE/'reference/tables').glob('*.csv')):
        actual=report/'tables'/ref.name
        if not actual.exists():raise RuntimeError('MISSING_TABLE:'+ref.name)
        left,right=pd.read_csv(ref),pd.read_csv(actual)
        pd.testing.assert_frame_equal(left,right,check_exact=False,rtol=1e-9,atol=1e-10)
        records.append({'table':ref.name,'rows':len(left),'match':True})
    if len(records)!=20:raise RuntimeError('REFERENCE_TABLE_SET_MISSING_EXPECTED_20')
    checks=[{'check':'20_tables_match_reference','pass':True}]
    thresholds=pd.read_csv(report/'sources/THRESHOLD_EQUIVALENCE.csv')
    checks.append({'check':'integer_endpoint_identity','pass':bool(
        thresholds.delta_noninteger_N.eq(0).all() and thresholds.event_label_mismatch_N.eq(0).all()
        and thresholds.N.tolist()==[961,445])})
    inc=pd.read_csv(analysis/'results/CONTINUOUS_ELSA_INCREMENT.csv')
    selected=inc[inc.metric.isin(['RMSE','MAE','R2'])]
    checks.append({'check':'all_nine_external_intervals_include_zero','pass':bool(
        len(selected)==9 and (selected.ci_lower<=0).all() and (selected.ci_upper>=0).all())})
    if not all(x['pass'] for x in checks):raise RuntimeError('SEMANTIC_RESULT_MISMATCH')
    write_json(report/'qa/REFERENCE_COMPARISON.json',{'checks':checks,'tables':records,
        'comparison':'all table values, not binary PDF/PNG identity; numerical tolerances 1e-9/1e-10'})
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['check','synthetic','reconstruct','figures','draw','analysis','full','compare'])
    parser.add_argument('--config',default='config.example.json')
    parser.add_argument('--output',help='Override output_root; paths relative to package unless absolute')
    parser.add_argument('--verify-data-hashes',action='store_true',help='Stream SHA-256 of all required raw files; no row extraction')
    args=parser.parse_args()
    config=json.loads(resolve_path(args.config).read_text(encoding='utf-8-sig'))
    out=resolve_path(args.output or config['output_root']);raw=resolve_path(config['raw_root'])
    # Never allow output inside raw files, nor output over distributed sources.
    if out==raw or out.is_relative_to(raw) or raw.is_relative_to(out):
        raise RuntimeError('RAW_AND_OUTPUT_MUST_BE_DISJOINT')
    if out==PACKAGE or any(out.is_relative_to(PACKAGE/p) for p in ['src','reference','docs','provenance']):
        raise RuntimeError('OUTPUT_OVERLAPS_DISTRIBUTED_PAYLOAD')
    analysis=out/'analysis';report=out/'report'
    for path in [analysis,report,out/'qa',analysis/'qa',analysis/'temp']:
        path.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update({'HRS_ELSA_ANALYSIS':str(analysis),'HRS_ELSA_REPORT':str(report),
        'HRS_ELSA_RAW':str(raw),'PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1',
        'MPLCONFIGDIR':str(out/'matplotlib_cache'),'TMP':str(analysis/'temp'),'TEMP':str(analysis/'temp')})
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[name]='1'
    count=source_check();versions=environment()
    write_json(out/'qa/ENVIRONMENT.json',versions)
    if args.mode=='check':
        inputs=check_inputs(raw,args.verify_data_hashes);rows=inputs['files']
        write_json(out/'qa/INPUT_FILE_CHECK.json',inputs)
        print(json.dumps({'source_records_verified':count,'environment':versions,
            'required_inputs':len(rows),'missing_inputs':sum(not r['exists'] for r in rows),
            'recorded_inputs_match':inputs['recorded_inputs_match']},indent=2))
        return
    if args.mode in ['figures','compare'] and not (PACKAGE/'reference/tables').is_dir():
        raise RuntimeError('OPTIONAL_REFERENCE_BUNDLE_NOT_INCLUDED')
    if args.mode in ['reconstruct','analysis','full']:
        inputs=check_inputs(raw,args.verify_data_hashes)
        write_json(out/'qa/INPUT_FILE_CHECK.json',inputs)
        if not inputs['recorded_inputs_match']:raise RuntimeError('RAW_INPUT_VERSION_OR_SELECTION_MISMATCH_SEE_INPUT_FILE_CHECK')
        if not versions['matches_recorded_packages'] or not versions['matches_recorded_python']:
            raise RuntimeError('NUMERICAL_ENVIRONMENT_DIFFERS_FROM_RECORDED_VERSION')
    if args.mode=='synthetic':
        subprocess_stage('tests/synthetic_checks.py',env)
    elif args.mode=='reconstruct':
        subprocess_stage('src/analysis/01_reconstruct_and_audit.py',env)
    elif args.mode in ['analysis','full']:
        # New output directory is required; partial OLS stage may be resumed
        # by executing that stage directly after its version bindings match.
        if list((analysis/'results').glob('*')) or list((analysis/'models').glob('*')):
            raise RuntimeError('USE_NEW_OUTPUT_ROOT_FOR_FULL_RUN')
        stages=[('01_reconstruct_and_audit.py',()),('02_continuous_ml.py',('ElasticNet',)),
                ('02_continuous_ml.py',('XGBoost',)),('03_binary.py',()),
                ('04_ols_adapter_qa.py',()),('06_ols_synthetic_stability.py',())]
        for script,extra in stages:subprocess_stage('src/analysis/'+script,env,*extra)
        bind_ols(analysis)
        for script in ['05_ols_two_stage.py','07_continuous_external.py','08_attrition.py',
                       '10_postfit_checks.py','11_binary_warning_replay.py','12_selection_convergence.py']:
            subprocess_stage('src/analysis/'+script,env)
        subprocess_stage('src/reporting/collect_sources.py',env)
        write_json(out/'qa/ANALYSIS_STAGES_COMPLETE.json',{'status':'COMPLETED_THIS_RUN',
            'model_refits':True,'participant_records_exported':False})
        if args.mode=='full':
            subprocess_stage('src/reporting/displays.py',env)
            if (PACKAGE/'reference/tables').is_dir():compare_tables(report,analysis)
            else:write_json(report/'qa/REFERENCE_COMPARISON.json',{
                'status':'NOT_AVAILABLE_CODE_ONLY_ARCHIVE','analysis_and_displays_recomputed':True})
    elif args.mode=='draw':
        subprocess_stage('src/reporting/displays.py',env)
    elif args.mode=='figures':
        # Use original aggregate references in a new output. Never import
        # common.py, load a model or access licensed raw data in this mode.
        if any((report/folder).exists() for folder in ['figures','tables','sources']):
            raise RuntimeError('USE_NEW_OUTPUT_ROOT_FOR_FIGURE_RUN')
        refs=PACKAGE/'reference'
        if not (refs/'analysis/results').is_dir():raise RuntimeError('OPTIONAL_REFERENCE_BUNDLE_NOT_INCLUDED')
        shutil.copytree(refs/'analysis/results',analysis/'results')
        shutil.copytree(refs/'report/sources',report/'sources')
        subprocess_stage('src/reporting/displays.py',env)
        compare_tables(report,analysis)
        write_json(out/'qa/FIGURE_ONLY_STATUS.json',{'status':'REFERENCE_AGGREGATE_REDRAW_COMPLETE',
            'raw_data_access':False,'model_refit':False,'analysis_recomputed':False})
    else:compare_tables(report,analysis)
    print('PIPELINE_MODE_COMPLETE='+args.mode,flush=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        print('PIPELINE_STOPPED|'+type(exc).__name__+'|'+str(exc),file=sys.stderr)
        sys.exit(1)
