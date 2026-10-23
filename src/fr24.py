"""Adapt observed runway events; retain raw records unchanged in data/*.json."""
from datetime import datetime
import math

from .input_data import InputDataError, number, require


def prepare_fr24(docs, config):
    c = config
    catalog = docs['aircraft_types']
    linking = catalog['input_linking']
    wizz_names = {name.strip().casefold() for name in c['demand']['calibration']['wizz_carrier_names']}
    profiles = docs['haul_categories']
    flights, seen, excluded = [], set(), []
    all_rows = []
    for kind in ('takeoffs', 'landings'):
        source = docs[kind]
        all_rows.extend(source['flights'])
        all_rows.extend(source.get('supplementary_boundary_flights', []))
    for row in all_rows:
        ident = row['record_id']
        require(ident not in seen, f'Duplicate FR24 record: {ident}')
        seen.add(ident)
        if not row['include_in_passenger_demand']:
            excluded.append(ident)
            continue
        direction = {'takeoff': 'departure', 'landing': 'arrival'}[row['event_type']]
        code = row['model_aircraft_type_code']
        key = linking['record_configuration_overrides'].get(ident,
                  linking['dataset_default_configuration_by_icao'].get(code))
        require(key in catalog['aircraft_types'], f'{ident}: missing aircraft configuration {code}')
        aircraft = catalog['aircraft_types'][key]
        capacity = number(aircraft['passenger_capacity'], f'{ident}.capacity', 1, integer=True)
        other = row['destination_airport_code'] if direction == 'departure' else row['origin_airport_code']
        when = datetime.fromisoformat(row['event_datetime_local'])
        require(when.utcoffset() is not None, f'{ident}: timestamp must include UTC offset')
        from zoneinfo import ZoneInfo
        when = when.astimezone(ZoneInfo(c['simulation']['timezone']))
        require(when.date().isoformat() == row['date'], f'{ident}: conflicting local date')
        airline = aircraft['category'] == 'airline'
        haul, basis = None, None
        if direction == 'departure':
            profile = profiles['by_destination'].get(other)
            if profile is None and not airline:
                profile = profiles['unknown_general_aviation']
            require(profile is not None, f'{ident}: missing haul category for {other}')
            haul, basis = profile['category'], profile['basis']
            require(haul in ('short', 'medium', 'long'), f'{ident}: invalid haul category')
        flights.append(dict(flight_id=ident, flight_identifier=row['flight_identifier_as_displayed'],
            direction=direction, seat_capacity=capacity, aircraft_configuration=key,
            category=aircraft['category'],
            airline_group=('wizz' if (row.get('carrier_as_displayed') or '').strip().casefold() in wizz_names else 'other') if airline else 'special',
            occupancy_profile='airline' if airline else 'business',
            haul_category=haul, haul_basis=basis, other_airport=other,
            runway_datetime=when, source_record=row))
    flights.sort(key=lambda r: r['flight_id'])
    cal = c['demand']['calibration']
    day = c['simulation']['date']
    day_rows = [r for r in flights if r['runway_datetime'].date().isoformat() == day]
    business = c['demand']['business_occupancy']
    empty = number(business['empty_probability'], 'empty probability', 0, 1)
    nonempty = number(business['nonempty_load_factor'], 'business load factor', 0, 1)
    business_lf = (1 - empty) * nonempty
    airline_seats = sum(r['seat_capacity'] for r in day_rows if r['occupancy_profile'] == 'airline')
    business_seats = sum(r['seat_capacity'] for r in day_rows if r['occupancy_profile'] == 'business')
    require(airline_seats > 0, 'No airline capacity on calibration day')
    target = number(cal['target_passenger_movements'], 'passenger target', 0)
    wizz_lf = number(cal['wizz_load_factor'], 'Wizz load factor', 0, 1)
    wizz_seats = sum(f['seat_capacity'] for f in day_rows if f['airline_group'] == 'wizz')
    other_seats = airline_seats - wizz_seats
    require(other_seats > 0, 'No other airline seats for calibration')
    lf = (target - business_seats * business_lf - wizz_seats * wizz_lf) / other_seats
    number(lf, 'calibrated other airline load factor', 0, 1)
    for f in flights:
        f['load_factor'] = (wizz_lf if f['airline_group'] == 'wizz' else lf) if f['occupancy_profile'] == 'airline' else business_lf
        f['expected_airline_passengers'] = f['seat_capacity'] * f['load_factor']
    target_share = number(cal['transfer_share'], 'uniform transfer share', 0, 1)
    expected_by_direction = dict(arrival=0., departure=0.)
    for f in flights:
        f['transfer_share'] = target_share
        f['expected_non_transfer_passengers'] = f['expected_airline_passengers'] * (1 - f['transfer_share'])
    for f in day_rows:
        expected_by_direction[f['direction']] += f['expected_non_transfer_passengers']
    return flights, dict(total_seats=airline_seats + business_seats,
        airline_seats=airline_seats, business_seats=business_seats,
        load_factor=lf, expected_business_passengers=business_seats * business_lf,
        target_passenger_movements=target, calibration_date=day,
        calibration_operations=len(day_rows), excluded_cargo_records=excluded,
        transfer_share=target_share, wizz_seats=wizz_seats, other_airline_seats=other_seats, wizz_load_factor=wizz_lf,
        expected_non_transfer_by_direction=expected_by_direction,
        expected_evtol_by_scenario={k: math.fsum(expected_by_direction.values()) * v
                                   for k, v in c['demand']['adoption_share'].items()},
        expectation_scope='calibration-day flight cohort before request-time filtering',
        boundary_limitations='Finite FR24 input coverage; gamma taxi times have unbounded support. Missing flights are not synthesized.')


def window_seconds(config, start_key='request_start_local', end_key='request_end_local'):
    from zoneinfo import ZoneInfo
    s = config['simulation']
    epoch = datetime.fromisoformat(s['date']).replace(tzinfo=ZoneInfo(s['timezone']))
    start, end = [datetime.fromisoformat(s[k]) for k in (start_key, end_key)]
    require(start.tzinfo is not None and end.tzinfo is not None and start < end,
            'Invalid time window')
    return start.timestamp()-epoch.timestamp(), end.timestamp()-epoch.timestamp()
