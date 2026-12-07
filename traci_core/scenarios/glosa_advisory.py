import traci
from ml_engine.src.logger import logging


class GlosaAdvisoryScenario:


    def __init__(self, ego_id: str = "ego_car", lead_id: str = "lead_car"):
        self.ego_id = ego_id
        self.lead_id = lead_id

        self.initial_setup_done = False
        self.approach_count = 0
        self.active_case = 0
        self.in_approach_zone = False
        self.last_tls_id = None
        self.queue_spawned_for_tls = set()

    def _set_ego_tls_state(self, tls_id: str, want_green: bool, duration: float):
       
        next_tls = traci.vehicle.getNextTLS(self.ego_id)
        ego_link_idx = next_tls[0][1] if next_tls else 0

        logics = traci.trafficlight.getAllProgramLogics(tls_id)
        if not logics or not logics[0].phases:
            return

        phases = logics[0].phases
        chosen_idx = 0
        for idx, phase in enumerate(phases):
            if ego_link_idx < len(phase.state):
                sig_char = phase.state[ego_link_idx]
                if want_green and sig_char in ("G", "g"):
                    chosen_idx = idx
                    break
                if not want_green and sig_char in ("r", "R"):
                    chosen_idx = idx
                    break

        traci.trafficlight.setPhase(tls_id, chosen_idx)
        traci.trafficlight.setPhaseDuration(tls_id, duration)

    def _spawn_intersection_queue(self, tls_id: str, current_step: int):

        if tls_id in self.queue_spawned_for_tls:
            return
        try:
            next_tls = traci.vehicle.getNextTLS(self.ego_id)
            ego_link_idx = next_tls[0][1] if next_tls else 0
            controlled_links = traci.trafficlight.getControlledLinks(tls_id)

            target_lane = None
            outgoing_lane = None
            if controlled_links and ego_link_idx < len(controlled_links) and controlled_links[ego_link_idx]:
                target_lane = controlled_links[ego_link_idx][0][0]    
                outgoing_lane = controlled_links[ego_link_idx][0][1] 

            if not target_lane or not outgoing_lane:
                return

            incoming_edge = target_lane.rsplit("_", 1)[0]   
            outgoing_edge = outgoing_lane.rsplit("_", 1)[0] 
            lane_len = traci.lane.getLength(target_lane)


            q_route_id = f"q_route_{tls_id}_{current_step}"
            traci.route.add(q_route_id, [incoming_edge, outgoing_edge])

            spawned = 0
            for idx, offset in enumerate([10.0, 20.0], start=1):
                q_pos = lane_len - offset
                if q_pos > 15.0:
                    q_id = f"glosa_queue_{tls_id}_{current_step}_{idx}"
                    traci.vehicle.add(
                        vehID=q_id,
                        routeID=q_route_id,
                        typeID="traffic_car",
                        depart="now",
                        departLane="0",
                        departPos=str(round(q_pos, 2)),
                        departSpeed="0.0",
                    )
                    traci.vehicle.setColor(q_id, (255, 50, 50, 255))
                    spawned += 1

            if spawned > 0:
                self.queue_spawned_for_tls.add(tls_id)
                logging.info(
                    f"Step {current_step}: Spawned {spawned} Red queue cars on '{target_lane}' -> '{outgoing_edge}'!"
                )
        except traci.TraCIException as err:
            logging.warning(f"Could not spawn GLOSA queue vehicles at {tls_id}: {err}")

    def update(self, current_step: int, active_vehicles: list, tls_info: dict = None):
        try:
            if not self.initial_setup_done:
                if self.lead_id in active_vehicles:
                    traci.vehicle.remove(self.lead_id)
                self.initial_setup_done = True

            if self.ego_id not in active_vehicles:
                return

            if not tls_info or not tls_info.get("has_tls", False):
                self.in_approach_zone = False
                self.active_case = 0
                return

            dist = tls_info["dist_to_tls"]
            tls_id = tls_info["tls_id"]

            if tls_id != self.last_tls_id:
                self.in_approach_zone = False
                self.active_case = 0
                self.last_tls_id = tls_id

            if dist <= 160.0 and not self.in_approach_zone:
                self.in_approach_zone = True
                self.approach_count += 1
                self.active_case = ((self.approach_count - 1) % 3) + 1

                if self.active_case == 1:
                    self._set_ego_tls_state(tls_id, want_green=False, duration=10.5)
                    logging.info(
                        f"\n[GLOSA CASE 1 @ {tls_id}] Red-to-Green Zero-Stop Glide triggered at dist={dist:.1f}m (RED: 10.5s)"
                    )

                elif self.active_case == 2:
                    self._set_ego_tls_state(tls_id, want_green=True, duration=25.0)
                    logging.info(
                        f"\n[GLOSA CASE 2 @ {tls_id}] Green Light Clear Pass triggered at dist={dist:.1f}m (GREEN)"
                    )

                elif self.active_case == 3:
                    self._set_ego_tls_state(tls_id, want_green=False, duration=35.0)
                    self._spawn_intersection_queue(tls_id, current_step)
                    logging.info(
                        f"\n[GLOSA CASE 3 @ {tls_id}] Queue-Aware Smooth Deceleration triggered at dist={dist:.1f}m (RED: 35.0s + Queue)"
                    )


            elif dist <= 160.0 and self.in_approach_zone and self.active_case == 2:
                self._set_ego_tls_state(tls_id, want_green=True, duration=10.0)

            elif dist > 165.0 and self.in_approach_zone:
                self.in_approach_zone = False
                self.active_case = 0

        except traci.TraCIException as err:
            logging.warning(f"GlosaAdvisoryScenario TraCI warning at step {current_step}: {err}")