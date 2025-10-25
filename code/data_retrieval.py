import random
import json
import os

from math import ceil
from datetime import datetime, timezone
from dateutil.relativedelta import relativedelta
from googleapiclient.discovery import build

# Set up the YouTube API
API_KEY = 'AIzaSyB9HSmfjXXpNtLTbO_2ShyLEhLJjmrGExE'
youtube = build('youtube', 'v3', developerKey=API_KEY)


def convert_to_time(opt_time, curr_time):
    """
    Converts an integer that represents a user selection and returns the
    earliest publish time that any desired video can have
    
    Returns None or RFC 3339 date-time value
    """
    start_time = None
    if opt_time == 1:   # Within the last 24 hrs
        start_time = curr_time - relativedelta(hours=24)
    elif opt_time == 2: # Within the last week
        start_time = (curr_time - relativedelta(days=7))
    elif opt_time == 3: # Within the last month
        start_time = curr_time - relativedelta(months=1)
    elif opt_time == 4: # Within the last year
        start_time = curr_time - relativedelta(months=1)
    else:              # Default value for all time
        return start_time
    return start_time.isoformat()


def get_channel_as_Dict(channel_id):
    """
    Given a channel ID, returns the channel metadata as a Dict via the Channels API
    """
    request = youtube.channels().list(
        part='snippet,statistics,brandingSettings',
        id=channel_id
    )
    response = request.execute()

    if response['items']:
        channel_item = response['items'][0]
        try:
            # Country feature is optional for channels (often not included )
            country = channel_item['brandingSettings']['channel']['country']
        except KeyError:
            # 'Global' channel with no set country
            return {
                "id": channel_id,
                "title": channel_item['snippet']['title'],
                "description": channel_item['snippet']['description'],
                "publishedAt": channel_item['snippet']['publishedAt'],
                "country": None
            } | channel_item['statistics']
        except Exception as e:
            raise e
        else:
            return {
                "id": channel_id,
                "title": channel_item['snippet']['title'],
                "description": channel_item['snippet']['description'],
                "publishedAt": channel_item['snippet']['publishedAt'],
                "country": country
            } | channel_item['statistics']
    else:
        return None

def get_videos_as_JSON(video_ids):
    """
    Given a list of video IDs, returns a video metadata as a
    JSON Serialized response object via the Videos API
    """
    # dislikeCount property was made private and will only be included in an API
    # response only if the request was authenticated by the video owner

    request = youtube.videos().list(
        part='snippet,statistics,contentDetails',
        id=','.join(video_ids)
    )
    response = request.execute()
    return response

def get_video_as_Dict(video_item, channels):
    """
    Given a video JSON object, returns the video metadata as a Dict
    """
    video_id = video_item['id']
    channel_id = video_item['snippet']['channelId']

    if channel_id not in channels:
        # Channel has not been seen yet
        channels[channel_id] = get_channel_as_Dict(channel_id) # Get official channel metadata as Dict
        channels[channel_id]['includedVideos'] = [video_id]
    else:
        # Channel has been seen before
        channels[channel_id]['includedVideos'].append(video_id)

    channel_item = channels[channel_id]

    return {
        "id": video_id,
        "title": video_item['snippet']['title'],
        "publishedAt": video_item['snippet']['publishedAt'],
        "channelId": channel_id,
        "duration": video_item['contentDetails']['duration'], 
        "subscriberCount": channel_item['subscriberCount'],
        "country": channel_item['country']
    } | video_item['statistics']



# Get random videos using the search endpoint
def retrieve_videos(keywords=['trending'], num_videos=200, video_duration='any', opt_time=0, save=False, dir_name='default'):
    """
    [INPUTS]
    keywords: List[str]  -  A list of keywords / keyphrases to query in search results
    video_duration: str  -  Either 'short' (<4 mins), 'medium' (4-20 mins), 'long' (> 20 mins), or 'any'
    num_videos: int      -  Number of unique videos to generate videos from
    opt_time: int        -  value between 0 and 4 representing selections for earliest video publishing date
    save: bool           -  save the contents in two csv files
    dir_name: str        -  name of directory to save contents in


    [OUTPUTS]
    videos: Dict  -  Curation of selected videos where
        videos[videoId] = {
            id: string
            title: string,
            channel = {..},
            id: string,
            duration: string [ISO 8601],
            viewCount: string,
            likeCount: string,
            favoriteCount: string,
            commentCount: string,
            country: string
        }

    channels: Dict - Curation of unique channels of those videos where
        channels[channelId] = {
            id, string
            title: string,
            description: string,
            publishedAt: string [ISO 8601],
            viewCount: unsigned long,
            subscriberCount: unsigned long,
            hiddenSubscriberCount: boolean,
            videoCount: unsigned long,
            country: string | None,
            includedVideos: list[int]
        }
    
    retrieval_time: Official reference time of query
    """
    videos = {}   # Dictionary of video metadata
    channels = {} # Dictionary of channel metadata

    attempts = 0                                           # Number of query attempts
    batch_size = min(50, ceil(num_videos / len(keywords))) # Number of queried videos per keyword
    maxAttempts = 2 * ceil(num_videos / batch_size)        # Maximum number of attempts
    repeats = 0                                            # Number of collisions in querying

    retrieval_time = datetime.now(timezone.utc) # Official start time of query
    start_time = convert_to_time(opt_time, retrieval_time) # Official earliest timestamp

    while len(videos) < num_videos and attempts < maxAttempts:
        query = random.choice(keywords)  # Choose a random keyword
        request = youtube.search().list( # Get a list of videos associated with the keyword via the Search API
            q=query,
            type='video',
            part='snippet',
            maxResults=min(batch_size, num_videos - len(videos)),
            videoDuration=video_duration,
            publishedAfter=start_time
        )
        search_response = request.execute()
        video_ids = [item['id']['videoId'] for item in search_response.get('items', [])]
        response = get_videos_as_JSON(video_ids) # Get the official video metadata as JSON

        for video_item in response.get('items', []):
            video_id = video_item['id']

            if video_id not in videos:
                # Video has not been saved yet
                videos[video_id] = get_video_as_Dict(video_item, channels)
            else:
                # Video has already been seen
                repeats += 1

        attempts += 1

    print(f"Retrieved {len(videos)} unique YouYube videos from {len(channels)} channels in {attempts} attempts ({repeats} collisions).")

    if save:
        if dir_name[-1] == '/':
            # Remove trailing '/'
            dir_name = dir_name[:-1]
        if not os.path.exists(dir_name):
            # Create directory if it doesn't already exist
            os.mkdir(dir_name)

        # Remove existing files
        if os.path.exists(f'{dir_name}/videos.json'):
            os.remove(f'{dir_name}/videos.json')
        if os.path.exists(f'{dir_name}/channels.json'):
            os.remove(f'{dir_name}/channels.json')

        with open(f'{dir_name}/videos.json','w') as f:
            # Write video metadata to JSON file
            json.dump(videos, f)
        with open(f'{dir_name}/channels.json','w') as f:
            # Write channel metadata to JSON file
            json.dump(channels, f)

        print(f"Videos and channels saved in {dir_name}/")
    return videos, channels, retrieval_time.isoformat()

if __name__ == "__main__":
    videos, channels, _ = retrieve_videos(keywords=["Cameroon", "Cameroun"], num_videos=10, save=True, dir_name='./data/cameroun')
    for vid in videos.values():
        print(f"{vid['title']} - https://www.youtube.com/channel/{vid['channelId']}")
