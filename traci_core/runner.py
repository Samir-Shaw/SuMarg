import os
os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"
import sys
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import traci
from traci_core.config import SIM_CONFIG_PATH, GLOSA_SIM_CONFIG_PATH, STEP_LENGTH, EGO_VEHICLE_ID
from traci_core.controllers.longitudinal_controller import LongitudinalController
from traci_core.controllers.overtaking_controller import OvertakingController
from traci_core.controllers.glosa_controller import GlosaController
from traci_core.collectors.sensor_utils import SensorUtils
from traci_core.collectors.v2i_spat_reader import V2ISpatReader
from traci_core.collectors.v2v_module import V2VModule
from traci_core.scenarios.emergency_braking import EmergencyBrakingScenario
from traci_core.scenarios.smart_overtaking import SmartOvertakingScenario
from traci_core.scenarios.glosa_advisory import GlosaAdvisoryScenario
from ml_engine.src.pipeline.predict_pipeline import PredictPipeline
from ml_engine.src.pipeline.overtaking_predict_pipeline import (
    OvertakingPredictPipeline,
    OvertakingCustomData
)
from ml_engine.src.pipeline.glosa_predict_pipeline import (
    GlosaPredictPipeline,
    GlosaCustomData
)
from ml_engine.src.logger import logging

MAX_STEPS = 450          #for overtaking and braking
GLOSA_MAX_STEPS = 1600   #for GLOSA


def parse_args():
    parser = argparse.ArgumentParser(description="SuMarg CAV Simulation Runner")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["braking", "overtaking", "glosa"],
        default="overtaking",
        help="Run 'braking' (Function A), 'overtaking' (Function B), or 'glosa' (Function C: V2I GLOSA Speed Advisory)"
    )
    return parser.parse_args()


def run(scenario_mode: str = "overtaking"):
    logging.info(f"Starting SuMarg Simulation [{scenario_mode.upper()} MODE]...")
    predictor = PredictPipeline()
    overtaking_predictor = OvertakingPredictPipeline() if scenario_mode == "overtaking" else None
    glosa_predictor = GlosaPredictPipeline() if scenario_mode == "glosa" else None
    v2v = V2VModule(comm_range_meters=150.0)

    LEAD_VEHICLE_ID = "lead_car"
    BLOCKER_VEHICLE_ID = "blocker_car"

    if scenario_mode == "braking":
        active_config_path = SIM_CONFIG_PATH
        max_sim_steps = MAX_STEPS
        scenario = EmergencyBrakingScenario(
            lead_id=LEAD_VEHICLE_ID,
            trigger_step=60,
            stop_duration=40,
            resume_speed=11.0
        )
    elif scenario_mode == "glosa":
        active_config_path = GLOSA_SIM_CONFIG_PATH
        max_sim_steps = GLOSA_MAX_STEPS
        scenario = GlosaAdvisoryScenario(
            ego_id=EGO_VEHICLE_ID,
            lead_id=LEAD_VEHICLE_ID
        )
    else:
        active_config_path = SIM_CONFIG_PATH
        max_sim_steps = MAX_STEPS
        scenario = SmartOvertakingScenario(
            ego_id=EGO_VEHICLE_ID,
            lead_id=LEAD_VEHICLE_ID,
            blocker_id=BLOCKER_VEHICLE_ID,
            trigger_step=60,
            clear_left_step=115,
            stop_duration=35,
            resume_speed=7.5
        )

    sumo_cmd = [
        "sumo-gui",
        "-c", str(active_config_path),
        "--step-length", str(STEP_LENGTH),
        "--start", "true",
        "--delay", "80"
    ]
    traci.start(sumo_cmd)

    initialized = False
    step_count = 0

    try:
        while traci.simulation.getMinExpectedNumber() > 0 and step_count < max_sim_steps:
            traci.simulationStep()
            step_count += 1
            active_vehicles = traci.vehicle.getIDList()

            if LEAD_VEHICLE_ID in active_vehicles:
                traci.vehicle.setLaneChangeMode(LEAD_VEHICLE_ID, 0)

            # Scenario updates
            if scenario_mode == "glosa":
                tls_info = V2ISpatReader.scan_upcoming_tls(EGO_VEHICLE_ID, max_range=200.0) if EGO_VEHICLE_ID in active_vehicles else {"has_tls": False}
                scenario.update(current_step=step_count, active_vehicles=active_vehicles, tls_info=tls_info)
            else:
                scenario.update(current_step=step_count, active_vehicles=active_vehicles, v2v_module=v2v)

            if EGO_VEHICLE_ID in active_vehicles:
                if not initialized:
                    if scenario_mode == "glosa":
                        GlosaController.initialize_vehicle(EGO_VEHICLE_ID)
                    else:
                        LongitudinalController.initialize_vehicle(EGO_VEHICLE_ID)
                        OvertakingController.initialize_vehicle(EGO_VEHICLE_ID)
                    traci.vehicle.setLaneChangeMode(EGO_VEHICLE_ID, 0)

                    try:
                        traci.gui.trackVehicle("View #0", EGO_VEHICLE_ID)
                        traci.gui.setZoom("View #0", 1200)
                    except traci.TraCIException as gui_err:
                        logging.warning(f"Camera lock: {gui_err}")

                    initialized = True

                ego_pos = traci.vehicle.getPosition(EGO_VEHICLE_ID)
                ego_lane = traci.vehicle.getLaneIndex(EGO_VEHICLE_ID)
                ego_edge = traci.vehicle.getRoadID(EGO_VEHICLE_ID)

                telemetry = SensorUtils.get_vehicle_telemetry(EGO_VEHICLE_ID)
                if not telemetry:
                    v2v.step_cleanup()
                    continue

                ego_speed = telemetry["speed"]
                speed_limit = telemetry["speed_limit"]

                #function - c
                if scenario_mode == "glosa" and glosa_predictor is not None:
                    glosa_features = V2ISpatReader.get_glosa_features(EGO_VEHICLE_ID, max_range=200.0)
                    if glosa_features is not None:
                        custom_glosa = GlosaCustomData(
                            dist_to_tls=glosa_features["dist_to_tls"],
                            signal_phase=glosa_features["signal_phase"],
                            time_to_switch=glosa_features["time_to_switch"],
                            ego_speed=glosa_features["ego_speed"],
                            queue_vehicles=glosa_features["queue_vehicles"],
                            speed_limit=min(glosa_features["speed_limit"], 10.0),
                        )
                        optimal_glide = glosa_predictor.predict(custom_glosa.get_data_as_dataframe())
                        GlosaController.apply_glide_speed(
                            ego_id=EGO_VEHICLE_ID,
                            target_glide_speed=optimal_glide,
                            current_speed=ego_speed,
                            signal_phase=int(glosa_features["signal_phase"]),
                            dist_to_tls=glosa_features["dist_to_tls"],
                            current_step=step_count,
                        )
                    else:

                        GlosaController.apply_smooth_speed(
                            ego_id=EGO_VEHICLE_ID,
                            desired_speed=5.5,
                            current_speed=ego_speed,
                            set_cruise_color=True,
                        )

                    v2v.step_cleanup()
                    continue

                radar = SensorUtils.detect_leader(EGO_VEHICLE_ID, radar_range=100.0, current_speed=ego_speed)

                raw_v2v_alerts = v2v.receive_for_vehicle(EGO_VEHICLE_ID, ego_pos)
                v2v_emergency = False

                for msg in raw_v2v_alerts:
                    if msg.get("event") == "EMERGENCY_BRAKE":
                        sender_id = msg.get("sender_id", LEAD_VEHICLE_ID)
                        if sender_id in active_vehicles:
                            sender_lane = traci.vehicle.getLaneIndex(sender_id)
                            sender_edge = traci.vehicle.getRoadID(sender_id)

                            is_same_corridor = (sender_edge == ego_edge and sender_lane == ego_lane)
                            is_radar_confirmed = (radar.get("leader_id") == sender_id)

                            if is_same_corridor or is_radar_confirmed:
                                v2v_emergency = True
                                break

                v2v_flag = 1 if v2v_emergency else 0

                if v2v_emergency:
                    logging.info("V2V SAME-LANE ALERT DETECTED: Passing emergency flag=1 to ML model.")

                #function - b
                overtake_triggered = False
                if scenario_mode == "overtaking" and overtaking_predictor is not None:
                    overtake_features = SensorUtils.get_overtaking_features_for_ml(
                        EGO_VEHICLE_ID, active_vehicles=active_vehicles, radar_range=100.0, safety_margin=18.0
                    )
                    if overtake_features is not None:
                        if v2v_emergency and radar.get("has_leader"):
                            overtake_features["lead_speed"] = 0.0

                        same_lane_leader = traci.vehicle.getLeader(EGO_VEHICLE_ID, 45.0)
                        if same_lane_leader is not None:
                            leader_id, leader_dist = same_lane_leader
                            actual_leader_speed = traci.vehicle.getSpeed(leader_id)
                            has_obstacle_ahead = (
                                leader_dist < 45.0
                                and (actual_leader_speed < (speed_limit - 2.0) or v2v_emergency)
                            )
                        else:
                            has_obstacle_ahead = False

                        if has_obstacle_ahead:
                            custom_data = OvertakingCustomData(
                                ego_speed=overtake_features["ego_speed"],
                                lead_distance=overtake_features["lead_distance"],
                                lead_speed=overtake_features["lead_speed"],
                                left_lane_available=overtake_features["left_lane_available"],
                                right_lane_available=overtake_features["right_lane_available"],
                                left_gap=overtake_features["left_gap"],
                                right_gap=overtake_features["right_gap"]
                            )
                            decision = overtaking_predictor.predict(custom_data.get_data_as_dataframe())
                        else:
                            decision = 0

                        overtake_triggered = OvertakingController.apply_decision(
                            ego_id=EGO_VEHICLE_ID,
                            decision=decision,
                            current_lane=overtake_features["current_lane"],
                            total_lanes=overtake_features["total_lanes"],
                            current_step=step_count
                        )

                #function - a
                if overtake_triggered:
                    LongitudinalController.apply_control(EGO_VEHICLE_ID, target_speed=speed_limit, duration=1.0)
                else:
                    target_speed = predictor.predict_target_speed(
                        ego_speed=ego_speed,
                        leader_speed=radar["leader_speed"],
                        leader_distance=radar["gap"],
                        relative_speed=radar["relative_speed"],
                        time_to_collision=radar["ttc"],
                        speed_limit=speed_limit,
                        v2v_emergency_flag=v2v_flag
                    )
                    LongitudinalController.apply_control(EGO_VEHICLE_ID, target_speed)

            else:
                if initialized:
                    logging.info("Ego vehicle completed route. Terminating simulation.")
                    break

            v2v.step_cleanup()

    except traci.TraCIException as e:
        logging.error(f"TraCI Runtime Exception: {e}")
    finally:
        traci.close()
        logging.info("Simulation closed cleanly.")


if __name__ == "__main__":
    args = parse_args()
    run(scenario_mode=args.mode)