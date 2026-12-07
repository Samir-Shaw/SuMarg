import traci
from ml_engine.src.logger import logging


class GlosaController:
    COLOR_GLIDING = (0, 220, 255, 255)      
    COLOR_GREEN_PASS = (0, 255, 100, 255)  
    COLOR_STOP_HOLD = (255, 165, 0, 255)   
    URBAN_CRUISE_CAP = 10.0   
    MAX_ACCEL_PER_STEP = 0.06  
    MAX_DECEL_PER_STEP = 0.22  

    @staticmethod
    def initialize_vehicle(ego_id: str) -> None:
        try:
            if ego_id in traci.vehicle.getIDList():
                traci.vehicle.setSpeedMode(ego_id, 31)
                traci.vehicle.setSpeedFactor(ego_id, 1.0)
                traci.vehicle.setMaxSpeed(ego_id, GlosaController.URBAN_CRUISE_CAP)
                traci.vehicle.setColor(ego_id, GlosaController.COLOR_GREEN_PASS)
        except traci.TraCIException:
            pass

    @staticmethod
    def apply_smooth_speed(
        ego_id: str,
        desired_speed: float,
        current_speed: float,
        set_cruise_color: bool = False,
    ) -> float:
       
        traci.vehicle.setMaxSpeed(ego_id, GlosaController.URBAN_CRUISE_CAP)
        capped_target = min(float(desired_speed), GlosaController.URBAN_CRUISE_CAP)
        diff = capped_target - current_speed

        if diff > GlosaController.MAX_ACCEL_PER_STEP:
            commanded_speed = current_speed + GlosaController.MAX_ACCEL_PER_STEP
        elif diff < -GlosaController.MAX_DECEL_PER_STEP:
            commanded_speed = current_speed - GlosaController.MAX_DECEL_PER_STEP
        else:
            commanded_speed = capped_target

        commanded_speed = max(0.0, round(commanded_speed, 2))
        traci.vehicle.setSpeed(ego_id, commanded_speed)
        if set_cruise_color:
            traci.vehicle.setColor(ego_id, GlosaController.COLOR_GREEN_PASS)
        return commanded_speed

    @staticmethod
    def apply_glide_speed(
        ego_id: str,
        target_glide_speed: float,
        current_speed: float,
        signal_phase: int,
        dist_to_tls: float,
        current_step: int,
        queue_vehicles: int = 0,
        time_to_switch: float = 10.0,
    ) -> str:
        try:
            if ego_id not in traci.vehicle.getIDList():
                return "INACTIVE"

            if signal_phase == 2 and queue_vehicles == 0 and time_to_switch > 4.0:
                effective_target = max(float(target_glide_speed), GlosaController.URBAN_CRUISE_CAP)
            elif signal_phase == 0 and dist_to_tls < 22.0:
                effective_target = 0.0
            else:
                effective_target = float(target_glide_speed)

            applied_speed = GlosaController.apply_smooth_speed(ego_id, effective_target, current_speed)

            if applied_speed <= 0.5 and dist_to_tls < 35.0:
                traci.vehicle.setColor(ego_id, GlosaController.COLOR_STOP_HOLD)
                state_label = "STOP_HOLD"
            elif signal_phase in (0, 1):
                traci.vehicle.setColor(ego_id, GlosaController.COLOR_GLIDING)
                state_label = "GLIDING"
            else:
                traci.vehicle.setColor(ego_id, GlosaController.COLOR_GREEN_PASS)
                state_label = "GREEN_PASS"

            if current_step % 20 == 0:
                logging.info(
                    f"Step {current_step}: GLOSA [{state_label}] -> "
                    f"Cmd: {applied_speed:.2f} m/s ({applied_speed * 3.6:.1f} km/h) | "
                    f"TLS Dist: {dist_to_tls:.1f}m | Phase: {signal_phase}"
                )

            return state_label

        except traci.TraCIException as err:
            logging.warning(f"GlosaController TraCI warning at step {current_step}: {err}")
            return "ERROR"