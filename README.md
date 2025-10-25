# YouTube Performance Projection Tool

By Deon Kouatchou. Created in April 2025.

## About

The purpose of this tool is to help YouTube content creators to get future projections of video engagement metrics based on information about the video and about the channel (e.g. video title, length, channel subscriber count, etc.).

Content creators have historically carried a brute-force or greedy-like approach to determining what titles, thumbnails, and little tricks work to get more exposure. There are two parts to this approach:

1. Attracting YouTube's recommendation algorithm to expand their viewer base.
2. Actually attracting viewers themselves to engage with their content.

This tool offers a proof-of-concept on a way to make this process easier for content creators using Google's free YouTube Data v3 API.

## Contents

As of right now, the project consists purely of backend code split into 3 major files: `data_retrieval.py`, `data_processing.py`, and `projection_model.py`. The code that uses YouTube Data v3 API function calls in `data_retrieval.py` was adapted from ChatGPT and any other code that is influenced from external sources includes explicit referencing in the comments. All of the code is original with none of it being open-source.

### Data Retrieval

`data_retrieval.py` contains code that uses the YouTube Data v3 API to query and retrieve important metadata from videos of interest and the channels of those videos.

The primary function that fulfills this is `retrieve_videos()`.

```
retrieve_videos(
    keywords: List[str],
    num_videos: int,
    video_duration: str,
    opt_time: int,
    save: bool,
    dir_name: str | None
) -> (videos: Dict, channels: Dict, retrieval_time: str [datetime ISO 8601])
```

**Arguments**
- `keywords`: List of key words or phrases that best describe your video content or desired title
- `num_videos`: Number of unique videos to populate the dataset
- `video_duration`: Can either be
  - `"short"` for videos under 4 mins
  - `"medium"` for videos between 4 and 20 mins (inclusive)
  - `"long"` for videos longer than 20 mins
  - `"any"` for all videos
- `opt_time`: Can either be
  - `0` for including all videos
  - `1` for videos published within the past 24 hours
  - `2` for videos published within the past 7 days
  - `3` for videos published within the past month
  - `4` for videos published within the past year
- `save`: save the queried videos and channel metadata into JSON files
- `dir_name`: the name of directory to save metadata in

**Returns**
- `videos`: Metadata of selected videos

    ```
    videos[video_id] = {
        id: str
        title: str,
        publishedAt: str [datetime ISO 8601]
        channel_id: str,
        duration: str [timedelta ISO 8601],
        viewCount: unsigned long,
        likeCount: unsigned long,
        dislikeCount: unsigned long,
        favoriteCount: unsigned long,
        commentCount: unsigned long,
        subscriberCount: unsigned long,
        country: str [ISO 3166-1 alpha-2]
    }```
  
- `channels`: Metadata of the channels of the videos

    ```
    channels[channel_id] = {
        id: str,
        title: str,
        description: str,
        publishedAt: datestring [datetime ISO 8601],
        country: str [ISO 3166-1 alpha-2],
        viewCount: unsigned long,
        subscriberCount: unsigned long,
        hiddenSubscriberCount: boolean,
        videoCount: unsigned long,
        includedVideos: List[int]
    }```

- `retrieval_time`: approximate start time of querying/retrieval

### Data Processing

`data_processing.py` contains code that is responsible for preparing the dataset for training, evaluation, and inference. This preparation includes datetime processing, feature normalization, one-hot encoding, and text vectorization.

Metadata from the videos dataset is partitioned the following way:
- `FEATURES` (predictors)
  - Numerical: `subscriberCount`
  - Numerical (datetime): `publishedAt`, `duration`
  - Categorical: `country`
  - Embeddings/Tokenized: `title`
- `OUTPUT` (responses)
  - `viewCount`
  - `likeCount`
  - `commentCount`

### Projection Model

`projection_model.py` contains the `ProjectionModel` class the weaves together the entire process.

There are three general ways to initialize the class
1. Wrap the `retrieve_videos()` function to create the datasets and convert them to Pandas DataFrames
2. Use existing datasets in dictionaries by converting them to DataFrames
3. Use existing datasets in JSON files by converting them to DataFrames

Once initialized, the object can then be trained on the datasets using `data_processing.py` functions, then evaluated and used for inference. The model currently used is SciKit-Learn's `RandomForestRegressor`.

The key function that the user will take advantage of is `predict()`.

```
ProjectionModel.predict(
    title: str,
    country: str,
    publish_date: str,
    duration: str [timedelta ISO 8601],
    num_subscribers: int
) -> (view_count: int, like_count: int, comment_count: int)
```

## Notes

### Limitations

One of the original objectives of this project was to be able to provide these metrics over time. That is to say, the user would be able to get predictions of their video performance a minute, an hour, a day, etc. after its release. However, a major setback is the lack of time series data available from YouTube's API service.

Instead, this "projection over time" gets approximated through the `publishedAt` feature. Videos become "dated" by taking the difference between the time it was published and the time the data was originally retrieved (`retrieval_time` variable).

There is, however, a critical flaw due to this. The returned metrics (views, likes, comments) reflect instead a prediction based on if the video of interest was published **in the past** and recorded at the retrieval time rather than in the future.

In addition, another major limitation is how the YouTube API query calls function themselves.

For a single Videos query call, only at most 50 videos can be gathered at once. In addition, the calls do not always generate unique videos and a high number of collisions may occur (this gets reported).

On a larger scale, the amount of data that can be obtained is restricted by the API's daily usage quotas. This on top of the collisions makes creating large datasets practically unfeasible.

### Extended Applications

While this tool was originally intended to support smaller content creators to help them grow in a competitive space, another interest application is in bias analysis, assuming ideal conditions with regards to the data services for this project.

YouTube's recommendations behave more like black-box algorithms and understanding the biases that may exist in this complex system is likely restrained to internal auditing and analysis due to data ownership. This tool can be used to help analyze it from the outside by creating unique datasets to explore metric projections on.

