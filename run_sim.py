from __future__ import annotations
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from src.input_data import load_inputs, InputDataError
from src.experiment import run_experiment, read_checkpoint_settings, digest


def main(argv=None):
    p=argparse.ArgumentParser(description='FR24 eVTOL fleet × initial allocation experiment')
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parent/'config.json')
    p.add_argument('--mode',choices=['experiment_grid','fleet_study','single_configuration'])
    p.add_argument('--fleet-size',type=int)
    p.add_argument('--scenario',choices=['low','medium','high'])
    p.add_argument('--allocation',choices=['airport','uniform','demand'])
    p.add_argument('--replications',type=int)
    p.add_argument('--seed',type=int)
    p.add_argument('--service-target',type=float)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--detailed',action='store_true',default=None)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--resume',type=Path)
    args=p.parse_args(argv)
    directory=None
    try:
        settings=read_checkpoint_settings(args.resume.resolve()) if args.resume else {}
        overrides={k:settings[k] for k in ['mode','fleet_size','demand_scenario','allocation_scenario','replications','base_seed'] if k in settings}
        for key,value in [('mode',args.mode),('fleet_size',args.fleet_size),('demand_scenario',args.scenario),
                          ('allocation_scenario',args.allocation),('replications',args.replications),('base_seed',args.seed)]:
            if value is not None:overrides[key]=value
        if overrides.get('mode')=='fleet_study':overrides['mode']='experiment_grid'
        data=load_inputs(args.config,overrides=overrides)
        if args.fleet_size is not None and data.config['run']['mode']!='single_configuration':
            raise ValueError('--fleet-size requires --mode single_configuration')
        if args.scenario is not None and data.config['run']['mode']=='experiment_grid':
            data.config['experiment']['demand_scenarios']=[args.scenario]
        if args.allocation is not None and data.config['run']['mode']=='experiment_grid':
            data.config['experiment']['allocation_scenarios']=[args.allocation]
        # Persist CLI grid filters in resume settings by rebuilding from metadata config.
        if args.resume:
            saved=json.loads((args.resume/'experiment_manifest.json').read_text(encoding='utf-8'))['config']
            if args.scenario is None:data.config['experiment']['demand_scenarios']=saved['experiment']['demand_scenarios']
            if args.allocation is None:data.config['experiment']['allocation_scenarios']=saved['experiment']['allocation_scenarios']
        from src.allocation import configurations_for
        data.configurations=configurations_for(data)
        target=args.service_target if args.service_target is not None else settings.get('target',data.config['service']['target_on_time_fraction'])
        if not 0<target<=1:raise ValueError('Service target must be in (0,1]')
        detailed=args.detailed if args.detailed is not None else settings.get('detailed',False)
        print(f'Other airline load factor: {data.calibration["load_factor"]:.8%}; Wizz Air: {data.calibration["wizz_load_factor"]:.3%}; transfer: {data.calibration["transfer_share"]:.0%}')
        print(f'Calibration date: {data.schedule["date"]}; requests 30 July 20:00–1 August 00:00; main cohort 31 July.')
        for cfg in data.configurations:
            print(cfg['demand_scenario'],cfg['allocation_scenario'],cfg['fleet_size'],cfg['initial_allocation'])
        print('Replications:',len(data.configurations)*data.config['run']['replications'])
        if args.check_only:return 0
        if args.resume and args.output_dir:raise ValueError('Use --resume or --output-dir, not both')
        directory=(args.resume or args.output_dir or data.output_directory/datetime.now(timezone.utc).strftime('study_%Y%m%dT%H%M%S_%fZ')).resolve()
        root=Path(__file__).resolve().parent
        hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__).resolve(),*sorted((root/'src').glob('*.py'))]}
        rows=run_experiment(data,directory,target=target,code_hash=digest(hashes),detailed=detailed,resume=bool(args.resume))
        print('Saved:',directory)
        return 0 if all(r['completed_replications']==data.config['run']['replications'] for r in rows) else 3
    except KeyboardInterrupt:
        print(f'Interrupted. Resume: python run_sim.py --resume "{directory}"',file=sys.stderr);return 130
    except (InputDataError,ValueError,RuntimeError,OSError,KeyError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 2


if __name__=='__main__':
    raise SystemExit(main())
