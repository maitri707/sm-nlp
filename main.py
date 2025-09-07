from scrapers.twitter_scraper import scrape_tweets_for_training
# from nlp.processor import process_tweets 

if __name__ == "__main__":
    print("--- Starting Social Media Analyzer ---")
    
    # Step 1: Scrape new data
    # scrape_tweets_for_training() # Commented out to avoid hitting the rate limit
    
    # Step 2: Process the collected data
    # process_tweets()
    
    print("--- Process finished ---")