import tweepy
import pandas as pd

BEARER_TOKEN = "TWITTER_BEARER_TOKEN"

def scrape_tweets_for_training():
    """
    Scrapes a broad set of English tweets from India to create a
    training dataset for our ML model.
    """
    client = tweepy.Client(BEARER_TOKEN)

    # =========================================================================
    # This "wide net" query finds potentially relevant English tweets from India.
    # The goal is to get a mix of relevant and irrelevant tweets for labeling.
    # =========================================================================
    query = (
        '('
        'cyclone OR tsunami OR flood OR earthquake OR "storm surge" OR "high tide"'
        ') '
        'place_country:IN lang:en -is:retweet'
    )

    print("Scraping a broad set of tweets for ML training...")
    
    # We ask for 100 results, but you can increase this up to the API's limit
    # to get more data for training.
    response = client.search_recent_tweets(
        query=query,
        max_results=100,
        tweet_fields=["created_at"]
    )

    if not response.data:
        print("No tweets were found for your query.")
        return

    # Process the response into a clean list of dictionaries
    tweet_list = []
    for tweet in response.data:
        tweet_list.append({
            'id': tweet.id,
            'text': tweet.text,
            'created_at': tweet.created_at
        })
    
    # Use pandas to save the data to a CSV file
    df = pd.DataFrame(tweet_list)
    output_path = 'data/twitter_training_data_raw.csv'
    df.to_csv(output_path, index=False)
    
    print(f"Success! Saved {len(tweet_list)} tweets for training to {output_path}")
