from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import difflib

app = Flask(__name__)

# Load books dataset (make sure to include image URLs)
books = pd.read_csv('Books.csv')
books['Clean-Title'] = books['Book-Title'].str.lower()

# Reduce dataset to top 10,000 books by frequency to save memory
top_books = books['Clean-Title'].value_counts().nlargest(10000).index
subset_books = books[books['Clean-Title'].isin(top_books)]

# Prepare TF-IDF and nearest neighbors model
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(subset_books['Clean-Title'])
nn = NearestNeighbors(n_neighbors=6, metric='cosine')
nn.fit(tfidf_matrix)

def recommend(book_title, n_recommendations=5):
    book_title = book_title.lower()
    clean_titles = subset_books['Clean-Title'].tolist()

    # 1. Fuzzy match input book title against known titles
    closest_matches = difflib.get_close_matches(book_title, clean_titles, n=1, cutoff=0.6)
    if not closest_matches:
        return []  # No close match found

    matched_title = closest_matches[0]
    idx = subset_books[subset_books['Clean-Title'] == matched_title].index[0]

    # 2. Find nearest neighbors for the matched title
    distances, indices = nn.kneighbors(tfidf_matrix[idx], n_neighbors=n_recommendations + 1)
    recs = subset_books.iloc[indices[0][1:]]

    # 3. Return relevant book details including image URL
    recs = recs[['Book-Title', 'Book-Author', 'Year-Of-Publication', 'Publisher', 'Image-URL-M']]
    return recs.to_dict(orient='records')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/recommend', methods=['POST'])
def recommend_books():
    data = request.json
    book_title = data.get('book_title', '')
    recommendations = recommend(book_title)
    return jsonify(recommendations)


if __name__ == '__main__':
    app.run(debug=True)
