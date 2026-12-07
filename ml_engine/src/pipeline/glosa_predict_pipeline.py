import sys
import pandas as pd

from ml_engine.src.exception import CustomException
from ml_engine.src.logger import logging
from ml_engine.src.utils import load_object
from traci_core.config import ROOT_DIR


class GlosaPredictPipeline:
    def __init__(self):
        self.model_path = ROOT_DIR / "ml_engine" / "artifacts" / "glosa_model.pkl"
        self.preprocessor_path = ROOT_DIR / "ml_engine" / "artifacts" / "glosa_preprocessor.pkl"

        self.model = load_object(file_path=str(self.model_path))
        self.preprocessor = load_object(file_path=str(self.preprocessor_path))
        logging.info("GlosaPredictPipeline initialized with saved artifacts.")

    def predict(self, features: pd.DataFrame) -> float:
        try:
            scaled_data = self.preprocessor.transform(features)
            prediction = float(self.model.predict(scaled_data)[0])

            speed_limit = float(features["speed_limit"].iloc[0])
            clamped_speed = max(0.0, min(speed_limit, prediction))
            return round(clamped_speed, 2)
        except Exception as e:
            raise CustomException(e, sys)


class GlosaCustomData:
    def __init__(
        self,
        dist_to_tls: float,
        signal_phase: int,
        time_to_switch: float,
        ego_speed: float,
        queue_vehicles: int,
        speed_limit: float,
    ):
        self.dist_to_tls = dist_to_tls
        self.signal_phase = signal_phase
        self.time_to_switch = time_to_switch
        self.ego_speed = ego_speed
        self.queue_vehicles = queue_vehicles
        self.speed_limit = speed_limit

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            custom_data_input_dict = {
                "dist_to_tls": [float(self.dist_to_tls)],
                "signal_phase": [int(self.signal_phase)],
                "time_to_switch": [float(self.time_to_switch)],
                "ego_speed": [float(self.ego_speed)],
                "queue_vehicles": [int(self.queue_vehicles)],
                "speed_limit": [float(self.speed_limit)],
            }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    data = GlosaCustomData(
        dist_to_tls=135.0,
        signal_phase=0,       # RED
        time_to_switch=14.0,
        ego_speed=13.8,
        queue_vehicles=1,
        speed_limit=13.89,
    )
    pred_df = data.get_data_as_dataframe()
    pipeline = GlosaPredictPipeline()
    glide_speed = pipeline.predict(pred_df)

    print(f"Predicted Optimal Glide Speed: {glide_speed} m/s ({round(glide_speed * 3.6, 1)} km/h)")