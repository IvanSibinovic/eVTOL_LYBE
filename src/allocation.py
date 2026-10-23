"""Initial allocations from expected demand, never from a replication's future."""
from datetime import datetime
from itertools import product
import math

import numpy as np
from scipy.stats import gamma, triang, truncnorm, qmc

from .flight_model import FlightModel
from .fr24 import window_seconds
from .input_data import require


def expected_origin_demand(data):
    c = data.config
    rule = c['initial_allocation']
    power = rule['integration_points_power']
    require(type(power) is int and 8 <= power <= 20, 'Integration power must be 8..20')
    u = qmc.Sobol(d=3, scramble=False).random_base2(power) + 0.5 / (2**power)
    def triangular(profile, col):
        lo, hi, mode = profile['minimum'], profile['maximum'], profile['mode']
        return 60 * triang.ppf(u[:, col], (mode-lo)/(hi-lo), loc=lo, scale=hi-lo)
    d = c['demand']
    access = triangular(d['terminal_access_min'], 1)
    process = triangular(d['airport_to_city']['terminal_processing_min'], 2)
    taxis = {}
    for direction in ('arrival', 'departure'):
        mu, sd = (d['taxi'][direction][k] for k in ('mean_min', 'stddev_min'))
        require(mu > 0 and sd > 0, 'Taxi mean and SD must be positive')
        taxis[direction] = 60 * gamma.ppf(u[:, 0], (mu/sd)**2, scale=sd**2/mu)
    earliness = {}
    for key, p in d['city_to_airport']['terminal_earliness_min']['profiles'].items():
        earliness[key] = 60 * truncnorm.ppf(u[:, 2], (p['minimum']-p['mean'])/p['stddev'],
            (p['maximum']-p['mean'])/p['stddev'], loc=p['mean'], scale=p['stddev'])
    from zoneinfo import ZoneInfo
    epoch = datetime.fromisoformat(c['simulation']['date']).replace(tzinfo=ZoneInfo(c['simulation']['timezone']))
    start, end = [datetime.fromisoformat(rule[k]).timestamp()-epoch.timestamp()
                  for k in ('demand_window_start_local', 'demand_window_end_local')]
    req_start, req_end = window_seconds(c)
    require(req_start <= start < end <= req_end, 'Allocation window outside request window')
    airport = next(v['id'] for v in data.network['vertiports'] if v['role']=='airport')
    weights = {v['id']: 0. for v in data.network['vertiports']}
    model = FlightModel.from_inputs(data)
    seats = data.aircraft['capacity']['passenger_seats']
    h = c['ground_handling']
    ground = 60 * (h['boarding']['fixed_min'] + seats*h['boarding']['per_passenger_min']
        + h['disembarking']['fixed_min'] + seats*h['disembarking']['per_passenger_min']
        + h['departure_finalization_min'] + c['service']['max_wait_to_boarding_min'])
    total = 0.
    for f in data.flights:
        runway = f['runway_datetime'].timestamp()-epoch.timestamp()
        expected = f['expected_non_transfer_passengers']
        if f['direction'] == 'arrival':
            times = runway + taxis['arrival'] + access + process
            weights[airport] += expected * np.mean((times >= start) & (times < end))
            total += expected * np.mean((times >= req_start) & (times < req_end))
        else:
            for city, share in d['city_assignment']['shares'].items():
                times = runway - taxis['departure'] - earliness[f['haul_category']] - access - ground - model.estimate(city, airport).duration_s
                weights[city] += expected * share * np.mean((times >= start) & (times < end))
                total += expected * share * np.mean((times >= req_start) & (times < req_end))
    data.calibration['expected_request_window_non_transfer'] = float(total)
    data.calibration['allocation_expected_non_transfer_by_origin'] = {k:float(v) for k,v in weights.items()}
    return weights


def allocate(size, scenario, priority, caps, weights):
    require(type(size) is int and 1 <= size <= sum(caps.values()), 'Invalid fleet size')
    require(len(priority) == len(set(priority)) and set(priority) == set(caps), 'Priority must list every port once')
    result = {p:0 for p in priority}
    if scenario == 'airport':
        require(size <= caps['LYBE'], 'All-at-airport allocation exceeds LYBE capacity')
        result['LYBE'] = size
    elif scenario == 'uniform' or (scenario == 'demand' and sum(weights.values()) == 0):
        for _ in range(size):
            candidates = [p for p in priority if result[p] < caps[p]]
            port = min(candidates, key=lambda p: (result[p], priority.index(p)))
            result[port] += 1
    elif scenario == 'demand':
        # Continuous proportional quotas with capacity capping and redistribution.
        remaining, active, quotas = float(size), list(priority), {}
        while active:
            mass = sum(weights[p] for p in active)
            q = {p:remaining*(weights[p]/mass if mass else 1/len(active)) for p in active}
            saturated = [p for p in active if q[p] > caps[p]]
            if not saturated:
                quotas.update(q)
                break
            for p in saturated:
                quotas[p] = float(caps[p]); remaining -= caps[p]; active.remove(p)
        result = {p:min(caps[p], math.floor(quotas[p]+1e-12)) for p in priority}
        for p in sorted(priority, key=lambda p: (-(quotas[p]-result[p]), priority.index(p))):
            if sum(result.values()) == size: break
            if result[p] < caps[p]: result[p] += 1
    else:
        raise ValueError(f'Unknown allocation scenario: {scenario}')
    require(sum(result.values()) == size and all(0 <= result[p] <= caps[p] for p in priority), 'Invalid allocation')
    return result


def configurations_for(data):
    c = data.config
    weights = expected_origin_demand(data)
    caps = {v['id']:v['parking_stands'] for v in data.network['vertiports']}
    priority = c['initial_allocation']['priority_order']
    if c['run']['mode'] == 'single_configuration':
        combinations = [(c['run']['fleet_size'], c['run']['demand_scenario'], c['run']['allocation_scenario'])]
    else:
        combinations = product(c['experiment']['fleet_sizes'], c['experiment']['demand_scenarios'], c['experiment']['allocation_scenarios'])
    result = []
    for size, scenario, allocation in combinations:
        require(scenario in c['demand']['adoption_share'], f'Unknown demand scenario {scenario}')
        result.append(dict(fleet_size=size, demand_scenario=scenario, allocation_scenario=allocation,
            replications=c['run']['replications'], initial_allocation=allocate(size, allocation, priority, caps, weights)))
    return result
