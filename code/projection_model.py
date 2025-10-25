import pandas as pd
import data_processing as dproc
import sklearn.metrics as metrics
import isodate

from typing import List, Dict
from datetime import datetime, timedelta, timezone
from data_retrieval import retrieve_videos
from sklearn.ensemble import RandomForestRegressor

class ProjectionModel:
    def __init__(self, **kwargs):
        if len(kwargs) == 2:
            # From JSON files
            self.create_from_JSON(**kwargs)
        elif len(kwargs) == 3:
            # From Python Dictionary
            self.create_from_Dict(**kwargs)
        elif len(kwargs) == 6:
            # From scratch (query)
            self.create_from_query(**kwargs)
        else:
            return None

    def create_from_query(self, keywords: List[str], num_videos: int, video_duration: str, opt_time: int, save: bool, dir_name: str):
        # Generating a completely new dataset
        videos, channels, retrieval_time = retrieve_videos(
            keywords, num_videos, video_duration, opt_time, save, dir_name
        )
        self.create_from_Dict(videos, channels, retrieval_time)

    def create_from_Dict(self, videos_dict: Dict, channels_dict: Dict, retrieval_time: str):
        # Using existing dictionaries
        self.videos_df = pd.DataFrame.from_dict(videos_dict, orient='index')
        self.channels_df = pd.DataFrame.from_dict(channels_dict, orient='index')
        self.retrieval_time = retrieval_time
    
    def create_from_JSON(self, dir_name: str, retrieval_time: str):
        # Using existing JSON files
        if dir_name[-1] == '/':
            dir_name = dir_name[:-1]
        self.videos_df = pd.read_json(f'{dir_name}/videos.json', orient='index')
        self.channels_df = pd.read_json(f'{dir_name}/channels.json', orient='index')
        self.retrieval_time = retrieval_time
    
    def train(self, test_size: float):
        X_proc, Y_proc, self.enc, self.x_scaler, self.vectorizer, self.y_scaler = dproc.transform_df(self.videos_df, self.retrieval_time)
        self.X_train, self.X_test, self.y_train, self.y_test = dproc.splitData(X_proc, Y_proc, test_size)
        self.model = RandomForestRegressor().fit(self.X_train, self.y_train)
        print(f"Trained RandomForestRegressor on {len(self.X_train)} videos.")
    
    def evaluate(self, X_test=None, y_test=None, include_metrics=True):
        """
        If X_test and y_test are None:
            Evaluate the model using the existing test set
        Otherwise:
            Evaluate using some new external test set
        """
        if X_test is None:
            assert(y_test is None)
            X_test = self.X_test
            y_test = self.y_test
        
        y_pred = self.model.predict(X_test)
        
        if include_metrics:
            # Metric selection taken from https://www.geeksforgeeks.org/random-forest-regression-in-python/
            print("MSE: ", metrics.mean_squared_error(y_test.to_numpy(), y_pred))
            print("R-Squared: ", metrics.r2_score(y_test.to_numpy(), y_pred))

        return (
            dproc.untransform_df(y_pred, self.y_scaler, response_only=True), 
            y_test if y_test is None else dproc.untransform_df(y_test, self.y_scaler, response_only=True)
        )
    
    def predict(self, title, country, publish_date, duration, num_subscribers, inference_date):
        """
        Evaluation function that is tailored towards expected user input.

        Given a title, country, time of publication, and video length, returns the projected
        view count, like count, and comment count.
        """
        df = pd.DataFrame([[title, country, inference_date, duration, num_subscribers]], columns=dproc.FEATURES)
        X, _, _, _, _, _ = dproc.transform_df(df, publish_date, self.enc, self.x_scaler, self.vectorizer, x_only=True)
        y, _ = self.evaluate(X, include_metrics=False)
        return y['viewCount'].iloc[0], y['likeCount'].iloc[0], y['commentCount'].iloc[0]   

if __name__ == "__main__":
    '''
    pmodel = ProjectionModel(
        keywords=["trending"],
        num_videos=5,
        video_duration="medium",
        opt_time=2,
        save=True,
        dir_name='./data/trending/'
    )'''
    pmodel = ProjectionModel(
        dir_name='./data/trending/',
        retrieval_time=(datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    )
    pmodel.train(0.3)
    pmodel.evaluate()
    ptime = (datetime.now(timezone.utc) - timedelta(hours=6)).isoformat()
    dtime = isodate.duration_isoformat(timedelta(minutes=58.3))
    views, likes, comments = pmodel.predict("YOU WON'T BELIEVE WHAT HAPPENS NEXT!! EP. 8: THE FINALE", "US", ptime, dtime)
    print(views, likes, comments)