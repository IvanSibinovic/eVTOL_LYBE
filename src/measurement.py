"""Separate request cohorts from whole-run operational accounting."""
from datetime import datetime
from .fr24 import window_seconds


def apply_measurement(result, data):
    from .results import passenger_rows, cohort_metrics
    rows = list(passenger_rows(result, data))
    start, end = window_seconds(data.config, 'measurement_start_local', 'measurement_end_local')
    req_start, _ = window_seconds(data.config)
    initial_start = datetime.fromisoformat(data.config['initial_allocation']['demand_window_start_local']).timestamp()-result.demand.epoch.timestamp()
    initial_end = datetime.fromisoformat(data.config['initial_allocation']['demand_window_end_local']).timestamp()-result.demand.epoch.timestamp()
    s = result.summary
    old = dict(s)
    metadata = {'scenario','fleet_size','replication_index','status','schema_version',
                'demand_fingerprint','diagnostics_enabled','start_time_s','end_time_s',
                'start_datetime','end_datetime','wait_limit_min'}
    s.clear()
    s.update({k:v for k,v in old.items() if k in metadata})
    s.update({'all_period_'+k:v for k,v in old.items() if k not in metadata})
    s.update(measurement_start_s=start, measurement_end_s=end,
        metric_scope='main service metrics: requests in measurement window; all_period_*: full simulation',
        resource_metric_scope='all_period; includes warm-up and completion tail')
    windows = [('day',start,end),('warmup',req_start,start),('initial',initial_start,initial_end),
               ('day_first_two_hours',start,min(start+7200,end))]
    for name,lo,hi in windows:
        subset = [p for p in rows if lo <= p['request_time_s'] < hi]
        values = cohort_metrics(subset)
        for key,value in values.items(): s[name+'_'+key] = value
        s[name+'_repositioning_departures'] = sum(not f.passenger_ids and f.takeoff_start_s is not None
            and lo <= f.takeoff_start_s < hi for f in result.flights)
        if name != 'day': continue
        s.update(generated_passengers=len(subset), completed_passenger_journeys=values['completed_journeys'],
            unfinished_passengers=len(subset)-values['completed_journeys'], boarded_within_limit=values['on_time_passengers'],
            fraction_boarding_within_wait_limit=values['fraction_boarding_within_wait_limit'] if old['status']=='completed' else None,
            mean_wait_to_boarding_min=values['wait_to_boarding_min_mean'],
            p95_wait_to_boarding_min=values['wait_to_boarding_min_p95'],
            max_wait_to_boarding_min=values['wait_to_boarding_min_max'])
        for port in (v['id'] for v in data.network['vertiports']):
            group = [p for p in subset if p['origin']==port]
            metric = cohort_metrics(group)
            s[port+'_requests'] = len(group)
            s[port+'_on_time_fraction'] = metric['fraction_boarding_within_wait_limit']
            s[port+'_wait_mean_min'] = metric['wait_to_boarding_min_mean']
