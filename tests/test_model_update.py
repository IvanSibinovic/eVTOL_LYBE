import copy
import unittest
from pathlib import Path
from dataclasses import asdict
import numpy as np

from src.input_data import load_inputs, InputDataError
from src.demand import generate_demand
from src.allocation import allocate, expected_origin_demand
from src.measurement import apply_measurement

ROOT=Path(__file__).resolve().parents[1]

class UpdatedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=load_inputs(ROOT/'config.json')
        cls.demand=generate_demand(cls.data)

    def test_calibration_and_cargo_exclusion(self):
        cal=self.data.calibration
        self.assertEqual(cal['airline_seats'],46320)
        self.assertEqual(cal['business_seats'],331)
        self.assertEqual(cal['wizz_seats'],7170)
        self.assertEqual(cal['other_airline_seats'],39150)
        self.assertAlmostEqual(cal['expected_evtol_by_scenario']['low'],324.672)
        self.assertTrue(all(f['transfer_share']==.2 for f in self.data.flights))
        self.assertTrue(all(f['load_factor']==.937 for f in self.data.flights if f['airline_group']=='wizz'))
        self.assertAlmostEqual(cal['load_factor'],.8618569821200511)
        daily=[f for f in self.data.flights if f['runway_datetime'].date().isoformat()=='2026-07-31']
        self.assertEqual(len(daily),357)
        self.assertAlmostEqual(sum(f['expected_airline_passengers'] for f in daily),40584)
        self.assertAlmostEqual(sum(f['expected_non_transfer_passengers'] for f in daily),40584*.8)
        self.assertFalse(any(f['source_record']['include_in_passenger_demand'] is False for f in self.data.flights))

    def test_preliminary_grid(self):
        configs=self.data.configurations
        self.assertEqual({(c['fleet_size'],c['allocation_scenario']) for c in configs},
                         {(4,'airport'),(4,'demand'),(5,'airport'),(5,'demand')})
        self.assertEqual(sum(c['replications'] for c in configs),40)

    def test_generation_uses_flight_specific_load_factor(self):
        for r in self.demand.flight_audit:
            if r['airline_group']=='wizz': self.assertEqual(r['load_factor'],.937)
            elif r['occupancy_profile']=='airline':
                self.assertAlmostEqual(r['load_factor'],.8618569821200511)

    def test_request_bounds_and_taxi_signs(self):
        self.assertEqual(self.demand.start_time_s,-14400)
        self.assertTrue(all(-14400<=r.request_time_s<86400 for r in self.demand.records))
        self.assertTrue(any(r.request_time_s<0 for r in self.demand.records))
        from datetime import datetime
        for f in self.demand.flight_audit:
            delta=(datetime.fromisoformat(f['estimated_block_datetime'])-datetime.fromisoformat(f['runway_datetime'])).total_seconds()/60
            self.assertAlmostEqual(delta, f['taxi_minutes']*(1 if f['direction']=='arrival' else -1),places=6)
        audit={f['flight_id']:f for f in self.demand.flight_audit}
        for r in self.demand.records:
            self.assertAlmostEqual(r.estimated_block_time_s,(datetime.fromisoformat(audit[r.airline_flight_id]['estimated_block_datetime'])-self.demand.epoch).total_seconds(),places=5)

    def test_common_random_demand_and_fresh_passenger_state(self):
        for cfg in self.data.configurations:
            self.assertEqual(asdict(self.demand),asdict(generate_demand(self.data,scenario=cfg['demand_scenario'])))
        self.assertNotEqual(self.demand.records,generate_demand(self.data,replication_index=1).records)
        a,b=self.demand.new_passengers(),self.demand.new_passengers()
        self.assertIsNot(a[0],b[0])

    def test_allocations_and_capacity_constraints(self):
        order=['LYBE','BW','JUG','DOR','LYBV','EXPO'];caps=dict(zip(order,[8,4,2,2,2,2]))
        self.assertEqual(list(allocate(8,'uniform',order,caps,{}).values()),[2,2,1,1,1,1])
        self.assertEqual(allocate(8,'airport',order,caps,{} )['LYBE'],8)
        weights=dict(zip(order,[0,100,0,0,0,0]))
        r=allocate(8,'demand',order,caps,weights)
        self.assertEqual(r['BW'],4)
        self.assertEqual(sum(r.values()),8)
        for cfg in self.data.configurations:
            self.assertEqual(sum(cfg['initial_allocation'].values()),cfg['fleet_size'])
            for key,v in cfg['initial_allocation'].items(): self.assertLessEqual(v,caps[key])
        with self.assertRaises(InputDataError):allocate(9,'airport',order,caps,{})

    def test_expected_allocation_independent_of_replication(self):
        data=copy.deepcopy(self.data)
        data.config['run']['base_seed']=1234
        weights=expected_origin_demand(data)
        self.assertEqual(weights,self.data.calibration['allocation_expected_non_transfer_by_origin'])
        # Check numerical convergence for the actual integer allocations.
        data.config['initial_allocation']['integration_points_power']=16
        fine=expected_origin_demand(data)
        caps={v['id']:v['parking_stands'] for v in data.network['vertiports']}
        for size in range(4,9):
            self.assertEqual(allocate(size,'demand',data.config['initial_allocation']['priority_order'],caps,fine),
                             allocate(size,'demand',data.config['initial_allocation']['priority_order'],caps,weights))

    def test_sila_rule_and_taxi_moments(self):
        # Many independent demand replications exercise the actual generation path.
        taxis={'arrival':[],'departure':[]};sila=[]
        for rep in range(160):
            demand=generate_demand(self.data,replication_index=rep)
            for r in demand.flight_audit:
                taxis[r['direction']].append(r['taxi_minutes'])
                if r['capacity']==1:sila.append(r['occupied_passenger_seats'])
        for direction,values in taxis.items():
            p=self.data.config['demand']['taxi'][direction]
            self.assertAlmostEqual(np.mean(values),p['mean_min'],delta=.08)
            self.assertAlmostEqual(np.std(values),p['stddev_min'],delta=.08)
        self.assertTrue(set(sila)<= {0,1})
        self.assertAlmostEqual(np.mean(sila),.37465,delta=.07)

    def test_invalid_calibration_rejected(self):
        from src.fr24 import prepare_fr24
        import json
        docs={k:json.loads(self.data.input_paths[k].read_text()) for k in ['aircraft_types','takeoffs','landings','haul_categories']}
        c=copy.deepcopy(self.data.config);c['demand']['calibration']['target_passenger_movements']=1000000
        with self.assertRaises(InputDataError):prepare_fr24(docs,c)

if __name__=='__main__':unittest.main()
