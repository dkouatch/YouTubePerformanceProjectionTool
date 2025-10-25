# Adapted from ChatGPT and HAII HW
from sklearn.feature_extraction.text import TfidfVectorizer

import numpy as np
import pandas as pd
import isodate

from datetime import datetime, timezone
from sklearn import preprocessing

from sklearn.model_selection import train_test_split

FEATURES = ['title', 'country', 'publishedAt', 'duration', 'subscriberCount']
FEATURES_NUM = ['publishedAt', 'duration', 'subscriberCount']
FEATURES_CAT = ['country']
FEATURES_TOK = ['title']
OUTPUT = ['viewCount', 'likeCount', 'commentCount']

# dislikeCount property was made private and will only be included in an API
# response only if the request was authenticated by the video owner

def datetime_to_numeric(publish_time, retrieval_time):
    """ 
    Returns the number of days between the time that the query was searched
    and the publish time of the video

    INPUTS
    - publish_time:     datestring
    - retrieval_time:   datetime

    OUTPUTS
    - time_diff: float
    """
    time_diff = retrieval_time - datetime.fromisoformat(publish_time)
    return time_diff.total_seconds() / (60 * 60 * 24)

def timedelta_to_numeric(duration_str):
    """
    Returns the duration of time in minutes

    INPUTS
    - duration_str: datestring

    OUTPUTS
    - duration: float
    """
    duration = isodate.parse_duration(duration_str)
    return duration.total_seconds() / 60

def process_time_features(df, retrieval_time):
    """
    Given a DataFrame, converts datetime columns to numeric types

    INPUTS
    - df:              pd.DataFrame
    - retrieval_time:  datestring

    OUTPUTS:
    - df:  pd.DataFrame
    """
    retrieval_time = datetime.fromisoformat(retrieval_time)
    df.loc[:, 'publishedAt'] = df['publishedAt'].apply(lambda publish_time: datetime_to_numeric(publish_time, retrieval_time))
    df.loc[:, 'duration'] = df['duration'].apply(timedelta_to_numeric)
    return df

# Create your interpretable models here
def transform_df(df, retrieval_time, enc=None, x_scaler=None, vectorizer=None, y_scaler=None, x_only=False):
    ''' If enc/scaler/vectorizer is None:
            df is the population dataset => create those objects
              (1) encode categorical features,
              (2) normalize numerical features,
              (3) vectorizes tokenizable features,
              (4) transform response features
        Otherwise:
            df is the sample dataset => apply the same existing encoding, scaling, & vectorization
    '''
    # Separate dataset into categorical and numerical features
    X_cat = df[FEATURES_CAT]
    X_num = df[FEATURES_NUM]
    X_tok = df[FEATURES_TOK]
    Y = None if x_only else df[OUTPUT]

    X_num = process_time_features(X_num, retrieval_time)

    if enc is None:
        assert(x_scaler is None and vectorizer is None and y_scaler is None and not x_only)

        # Fit encoding of categorical features
        enc = preprocessing.OneHotEncoder(handle_unknown='ignore')
        enc.fit(X_cat) # fit the encoder to categories in our data

        # Fit scaling of numeric features
        x_scaler = preprocessing.StandardScaler()
        x_scaler.fit(X_num)

        y_scaler = preprocessing.StandardScaler()
        y_scaler.fit(Y)

        # Token Pattern adapted from https://stackoverflow.com/questions/57333183/sk-learn-countvectorizer-keeping-emojis-as-words
        vectorizer = TfidfVectorizer(token_pattern=r'[^\s]+', max_features=500) # Character = any non-space character
        vectorizer.fit(X_tok)
    
    # Apply transformations
    one_hot = enc.transform(X_cat)
    X_cat_proc = pd.DataFrame(one_hot.toarray(), columns=enc.get_feature_names_out())

    x_scaled = x_scaler.transform(X_num)
    X_num_proc = pd.DataFrame(x_scaled, columns=FEATURES_NUM)

    Y_proc = None if x_only else pd.DataFrame(y_scaler.transform(Y), columns=OUTPUT).fillna(0)

    vecs = vectorizer.transform(X_tok).toarray()
    X_tok_proc = pd.DataFrame(vecs, columns=FEATURES_TOK)

    # Concatenate and return
    X_proc = pd.concat([X_num_proc, X_cat_proc, X_tok_proc], axis=1, sort=False)
    X_proc = X_proc.fillna(0)
    return X_proc, Y_proc, enc, x_scaler, vectorizer, y_scaler

def untransform_df(df_proc, scaler, enc=None, vectorizer=None, response_only=False):
    ''' If response_only is True:
            Inputs are only relevant for inverse transforming the response variables Y
        Otherwise:
            Perform inverse transformation of the predictors/features X
    '''
    if response_only:
        assert(enc is None and vectorizer is None)
        return pd.DataFrame(scaler.inverse_transform(df_proc), columns=OUTPUT)
    
    assert(enc is not None and vectorizer is not None)

    X_num_proc = df_proc[FEATURES_NUM]
    X_tok_proc = df_proc[FEATURES_TOK]
    X_cat_proc = df_proc.drop(columns=FEATURES_NUM + FEATURES_TOK, axis=1)

    # Inverse transformations
    X_cat = enc.inverse_transform(X_cat_proc)
    X_num = scaler.inverse_transform(X_num_proc)
    X_tok = vectorizer.inverse_transform(X_tok_proc)

    X_data = np.concatenate([X_num, X_cat, X_tok], axis=1) # Not exactly 1-to-1 due to nan values
    X = pd.DataFrame(X_data, columns=FEATURES_NUM+FEATURES_CAT+FEATURES_TOK)
    return X

def splitData(df_X, df_Y, test_size=0.30):
    """
    Splits the data into training and testing sets
    """
    assert(0 < test_size and test_size < 1)
    X_train, X_test, y_train, y_test = train_test_split(df_X, df_Y, test_size=0.30)
    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    videos_df = pd.read_json('./data/trending/videos.json', orient='index')
    channels_df = pd.read_json('./data/trending/channels.json', orient='index')
    currTime = datetime.now(timezone.utc).isoformat()

    X_proc, Y_proc, enc, x_scaler, vectorizer, y_scaler = transform_df(videos_df, currTime)
    X_train, X_test, y_train, y_test = splitData(X_proc, Y_proc)
