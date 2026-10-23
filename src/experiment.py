"""Full factorial study with common demand and resumable per-run checkpoints."""
from __future__ import annotations
import hashlib
import json
import sqlite3
from pathlib import Path
from statistics import mean
from dataclasses import asdict

from .demand import generate_demand
from .simulation import run_replication, save_replication
from .results import compact_replication, estimate, write_excel_csv

CHECKPOINT = 'study_checkpoint.sqlite3'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def read_checkpoint_settings(directory):
    db = sqlite3.connect((Path(directory)/CHECKPOINT).as_uri()+'?mode=ro', uri=True)
    try: return json.loads(db.execute('SELECT content FROM metadata WHERE id=1').fetchone()[0])['settings']
    finally: db.close()


def export_reports(db, directory, data, target, replications):
    rows = [json.loads(x[0]) for x in db.execute('SELECT content FROM runs ORDER BY scenario,allocation,fleet,rep')]
    if not rows: return []
    write_excel_csv(directory/'replications.csv', rows, list(rows[0]))
    summaries = []
    for cfg in data.configurations:
        subset = [r for r in rows if (r['scenario'],r['allocation_scenario'],r['fleet_size']) ==
                  (cfg['demand_scenario'],cfg['allocation_scenario'],cfg['fleet_size'])]
        done = [r for r in subset if r['status']=='completed']
        fractions = [r['fraction_boarding_within_wait_limit'] for r in done if r['fraction_boarding_within_wait_limit'] is not None]
        summary = dict(scenario=cfg['demand_scenario'],allocation_scenario=cfg['allocation_scenario'],
            fleet_size=cfg['fleet_size'],initial_allocation=json.dumps(cfg['initial_allocation'],sort_keys=True),
            expected_replications=replications,observed_replications=len(subset),completed_replications=len(done),
            zero_demand_replications=sum(r['generated_passengers']==0 for r in done),
            meets_service_target=(mean(fractions)>=target if fractions and len(done)==replications else None))
        for key in rows[0]:
            if key in ('fleet_size','replication_index','schema_version'): continue
            values = [r[key] for r in done if isinstance(r.get(key),(int,float)) and not isinstance(r[key],bool)]
            if not values and not any(isinstance(r.get(key),(int,float)) and not isinstance(r[key],bool) for r in rows): continue
            for suffix,value in estimate(values,data.config['outputs']['confidence_level']).items():
                summary[f'{key}__{suffix}'] = value
        summaries.append(summary)
    fields=list(dict.fromkeys(k for r in summaries for k in r))
    write_excel_csv(directory/'summary.csv', summaries, fields)
    selections=[]
    for scenario in sorted({c['demand_scenario'] for c in data.configurations}):
        for allocation in sorted({c['allocation_scenario'] for c in data.configurations}):
            group=[r for r in summaries if r['scenario']==scenario and r['allocation_scenario']==allocation]
            if not group:continue
            qualifying=[r['fleet_size'] for r in group if r['meets_service_target'] is True]
            complete=all(r['completed_replications']==replications for r in group)
            sizes=sorted(r['fleet_size'] for r in group)
            smallest=min(qualifying) if qualifying else None
            status=('incomplete_or_failed' if not complete else
                    'preliminary_only_no_final_fleet_decision' if data.config['experiment'].get('phase')=='preliminary' else
                    'single_configuration_no_minimum_search' if data.config['run']['mode']=='single_configuration' else
                    'test_smaller_fleets' if smallest==sizes[0] else
                    'extend_upper_range' if smallest is None else 'smallest_qualifying_tested_fleet')
            selections.append(dict(scenario=scenario,allocation_scenario=allocation,
                smallest_qualifying_tested_fleet=smallest,status=status,service_target=target,
                scope='tested fleet sizes only; criterion uses day-request cohort mean, not CI bound'))
    write_excel_csv(directory/'selection.csv', selections, list(selections[0]))
    return summaries


def run_experiment(data, directory, *, target=.95, code_hash='', detailed=False, resume=False, progress=print):
    directory=Path(directory).resolve()
    if not resume: directory.mkdir(parents=True, exist_ok=False)
    elif not (directory/CHECKPOINT).is_file(): raise ValueError('Resume checkpoint not found')
    settings=dict(data.config['run'],detailed=detailed,target=target)
    metadata=dict(format_version=2,settings=settings,config_sha256=digest(data.config),
        input_sha256=data.input_sha256,code_sha256=code_hash)
    db=sqlite3.connect(directory/CHECKPOINT)
    db.executescript('''CREATE TABLE IF NOT EXISTS metadata(id INTEGER PRIMARY KEY,content TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS runs(scenario TEXT,allocation TEXT,fleet INTEGER,rep INTEGER,content TEXT NOT NULL,
        PRIMARY KEY(scenario,allocation,fleet,rep));
      CREATE TABLE IF NOT EXISTS demand(scenario TEXT,rep INTEGER,fingerprint TEXT,audit TEXT,PRIMARY KEY(scenario,rep));''')
    previous=db.execute('SELECT content FROM metadata WHERE id=1').fetchone()
    if previous and json.loads(previous[0])!=metadata:
        db.close();raise ValueError('Resume rejected: code, configuration or input data differ')
    if not previous:
        db.execute('INSERT INTO metadata VALUES(1,?)',(json.dumps(metadata),));db.commit()
    snapshot=dict(metadata=metadata,config=data.config,calibration=data.calibration,configurations=data.configurations,
        unresolved_assumptions=['main experiment fleet sizes to be selected after preliminary results',
          'haul category assumptions documented per airport in haul_categories.json',
          'finite boundary flight coverage with unbounded gamma taxi tails'],
        metric_scope='day cohort: request timestamp in [31 July 00:00,1 August 00:00); all_period: full run')
    (directory/'experiment_manifest.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    repetitions=data.config['run']['replications']
    try:
        for scenario in dict.fromkeys(c['demand_scenario'] for c in data.configurations):
            configs=[c for c in data.configurations if c['demand_scenario']==scenario]
            for rep in range(repetitions):
                pending=[c for c in configs if not db.execute('SELECT 1 FROM runs WHERE scenario=? AND allocation=? AND fleet=? AND rep=?',
                    (scenario,c['allocation_scenario'],c['fleet_size'],rep)).fetchone()]
                if not pending:continue
                demand=generate_demand(data,scenario=scenario,replication_index=rep)
                fingerprint=digest([asdict(r) for r in demand.records])
                stored=db.execute('SELECT fingerprint FROM demand WHERE scenario=? AND rep=?',(scenario,rep)).fetchone()
                if stored and stored[0]!=fingerprint: raise ValueError('Demand changed on resume')
                db.execute('INSERT OR IGNORE INTO demand VALUES(?,?,?,?)',
                    (scenario,rep,fingerprint,json.dumps(demand.flight_audit)));db.commit()
                for cfg in pending:
                    result=run_replication(data,cfg,rep,demand=demand,detailed=detailed)
                    row=compact_replication(result,data,config_hash=metadata['config_sha256'],code_hash=code_hash,target=target)
                    row['initial_allocation']=json.dumps(cfg['initial_allocation'],sort_keys=True)
                    if detailed:
                        folder=directory/'debug'/f'{scenario}_{cfg["allocation_scenario"]}_{cfg["fleet_size"]}'/f'rep_{rep:04d}'
                        if not folder.exists():save_replication(result,folder,data)
                    db.execute('INSERT INTO runs VALUES(?,?,?,?,?)',(scenario,cfg['allocation_scenario'],cfg['fleet_size'],rep,json.dumps(row,allow_nan=False)))
                    db.commit()
                    value=row['fraction_boarding_within_wait_limit']
                    progress(f'{scenario}; {cfg["allocation_scenario"]}; fleet={cfg["fleet_size"]}; rep={rep+1}/{repetitions}; service={value}; {row["status"]}',flush=True)
                export_reports(db,directory,data,target,repetitions)
        return export_reports(db,directory,data,target,repetitions)
    finally:
        try: export_reports(db,directory,data,target,repetitions)
        finally: db.close()
