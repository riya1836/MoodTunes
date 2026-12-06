# MoodTunes – Personalized Music Recommendation System 🎵

MoodTunes is an **ML-powered music recommendation system** that combines unsupervised learning, content-based filtering, audio-feature similarity and user feedback to deliver personalized and explainable music recommendations.

The application explores how machine learning techniques can be used to understand musical characteristics and recommend tracks based on mood, similarity and individual listening preferences.

Unlike a basic music catalogue, MoodTunes provides multiple recommendation approaches, allowing users to discover music through mood-based exploration, similar-track recommendations and personalized suggestions.

**Live Application:** https://mood-tunes-hazel.vercel.app/

**GitHub Repository:** https://github.com/riya1836/MoodTunes

---

## 1. Features

### 1.1 Music Discovery

- **Track Search:** Search for songs in the music catalogue by track name and artist.
- **Mood-Based Recommendations:** Discover music across five moods – Happy, Calm, Sad, Energetic and Focus.
- **Similar Tracks:** Find songs related to a selected track using audio-feature similarity and genre relevance.
- **Made For You:** Receive personalized music recommendations based on listening activity and user feedback.

### 1.2 Personalized Music Experience

- **Like and Dislike:** Provide feedback on recommended tracks to influence future recommendations.
- **Saved Tracks:** Save preferred songs to a personal library.
- **Listening History:** Keep track of recently played songs.
- **Recommendation Explanations:** Understand why a track is recommended through comparisons of musical characteristics.

### 1.3 User Authentication

- User registration and login.
- Supabase-based authentication.
- User-specific listening activity and feedback.
- Personalized access to saved music and recommendations.

---

## 2. Technology Stack

| Category | Technologies | Purpose |
|---|---|---|
| Frontend | React, JavaScript, Vite | User interface and client-side functionality |
| Backend | Python, FastAPI | Recommendation APIs and application logic |
| Machine Learning | Scikit-learn | Clustering and similarity-based recommendation techniques |
| Data Processing | Pandas, NumPy | Dataset cleaning, transformation and numerical operations |
| Feature Scaling | Scikit-learn preprocessing | Scaling audio features before similarity calculations |
| Similarity Analysis | Cosine Similarity, Euclidean Distance | Comparing tracks and calculating recommendation distances |
| Database | Supabase | Persistent user-related application data |
| Authentication | Supabase Auth | User registration and authentication |
| API Communication | REST APIs, HTTPX | Communication between application components |
| Testing | Pytest | Backend testing |
| Frontend Deployment | Vercel | Hosting the React application |
| Backend Deployment | Render | Hosting the FastAPI application |
| Version Control | Git, GitHub | Source code management |

---

## 3. Dataset

MoodTunes uses the **Spotify Tracks Cleaned** dataset hosted on Hugging Face.

**Dataset Source:**  
https://huggingface.co/datasets/vancenceho/spotify-tracks-clean

### Dataset Overview

| Property | Details |
|---|---|
| Dataset | Spotify Tracks Cleaned |
| Source | Hugging Face |
| Raw dataset records | 113,999 |
| Unique tracks after preprocessing | 89,740 |
| Data format | CSV |
| Usage | Music analysis and recommendation |

### Audio Features Used

The recommendation pipeline works with numerical audio characteristics of tracks.

| Feature | Description |
|---|---|
| Danceability | Describes how suitable a track is for dancing |
| Energy | Represents the intensity and activity of a track |
| Valence | Describes the musical positivity conveyed by a track |
| Acousticness | Indicates the acoustic characteristics of a track |
| Tempo | Represents the speed of a track in beats per minute |
| Instrumentalness | Estimates the extent to which a track contains no vocals |
| Speechiness | Detects the presence of spoken words in a track |
| Liveness | Indicates the likelihood of a live performance recording |
| Loudness | Represents the overall loudness of a track |

These features provide a numerical representation of music that can be used by machine learning algorithms.

### Dataset Preprocessing

The dataset undergoes preprocessing before recommendation models are used.

The preprocessing pipeline includes:

1. Loading the raw CSV dataset.
2. Removing unnecessary columns.
3. Handling duplicate track IDs.
4. Aggregating genre information for tracks.
5. Handling track metadata and popularity values.
6. Preparing the numerical audio features.
7. Scaling the selected features for machine learning operations.

The cleaned dataset contains **89,740 unique tracks**.

The raw dataset is not stored in the GitHub repository. It is downloaded automatically when required by the backend.

The dataset loader also verifies the downloaded file using a SHA-256 checksum to ensure that the expected dataset version is being used.

---

## 4. System Architecture

MoodTunes follows a client-server architecture in which the React frontend communicates with a FastAPI backend through REST APIs.

```text
                      USER
                        |
                        v
             +----------------------+
             |    React Frontend   |
             |      (Vite)         |
             +----------+-----------+
                        |
                   REST API Calls
                        |
                        v
             +----------------------+
             |    FastAPI Backend  |
             |   Application APIs  |
             +----------+-----------+
                        |
          +-------------+----------------+
          |             |                |
          v             v                v
  +---------------+ +-------------+ +---------------+
  | Data          | | Recommendation| | User         |
  | Preprocessing | | Engine        | | Personalization|
  +-------+-------+ +------+-------+ +-------+-------+
          |                |                 |
          v                v                 v
  +---------------+ +-------------+ +---------------+
  | Audio Feature | | ML Models   | | Supabase      |
  | Preparation   | | Similarity   | | Database      |
  +---------------+ | Analysis     | +---------------+
                    +-------------+
                        |
                        v
              Recommendation Results
                        |
                        v
                 React Frontend
                        |
                        v
                       USER
```

### Architecture Components

**React Frontend**

- Displays the music discovery interface.
- Handles search, mood selection and track interactions.
- Sends requests to the backend APIs.
- Displays recommendation results and explanations.

**FastAPI Backend**

- Exposes REST API endpoints.
- Loads the processed dataset and saved ML artifacts.
- Handles recommendation requests.
- Coordinates recommendation, personalization and feedback operations.

**Recommendation Engine**

- Processes selected audio features.
- Calculates similarity between tracks.
- Generates mood-based recommendations.
- Produces explanations for recommended tracks.

**Supabase**

- Handles user authentication.
- Stores user-related application data, including feedback and listening activity.

---

## 5. Recommendation System

MoodTunes implements multiple recommendation strategies to support different music discovery scenarios.

### 5.1 Audio Feature Engineering

Music is represented through numerical audio features rather than relying only on track names or artists.

The selected features are prepared and scaled before being passed to the recommendation algorithms.

Feature scaling is important because audio features such as tempo and danceability operate on different numerical ranges.

MoodTunes uses a fitted scaler to transform the numerical features into a comparable representation.

The same preprocessing configuration is reused when preparing new recommendation inputs.

### 5.2 Unsupervised Learning – K-Means Clustering

K-Means clustering is used to explore patterns and group tracks based on their audio characteristics.

The algorithm partitions tracks into clusters based on their feature representations.

**Working:**

1. Select the numerical audio features.
2. Scale the selected features.
3. Choose the number of clusters, K.
4. Initialize cluster centroids.
5. Assign each track to its nearest centroid.
6. Recalculate centroids based on assigned tracks.
7. Repeat until the clustering process converges.

The project also uses different K values in clustering experiments, with:

- **Elbow Method:** Helps identify a suitable number of clusters by observing changes in within-cluster sum of squares (inertia).
- **Silhouette Score:** Evaluates how well-separated the resulting clusters are.

The resulting clustering experiments help analyze patterns in the dataset and understand relationships between tracks.

### 5.3 Mood-Based Recommendation

MoodTunes supports five predefined moods:

| Mood | General Musical Characteristics |
|---|---|
| Happy | Positive valence and energetic characteristics |
| Calm | Lower energy and more relaxed characteristics |
| Sad | Lower valence and softer musical characteristics |
| Energetic | Higher energy and danceability |
| Focus | Musical characteristics suited to a focused listening experience |

Each mood is represented using a target audio-feature profile.

Different feature weights are assigned to represent the importance of individual musical characteristics for each mood.

**Recommendation Process:**

1. The user selects a mood.
2. The system retrieves the corresponding mood profile.
3. The profile is transformed using the fitted feature scaler and preprocessing configuration.
4. Weighted Euclidean distance is calculated between the target profile and candidate tracks.
5. Tracks with smaller distances are ranked closer to the selected mood.
6. Artist diversity is applied to improve recommendation variety.

The distance calculation can be represented as:

\[
D(x,m)=\sqrt{\sum_{i=1}^{n}w_i(x_i-m_i)^2}
\]

Where:

- \(x_i\) = Audio feature of a candidate track.
- \(m_i\) = Corresponding target mood feature.
- \(w_i\) = Weight assigned to that feature.
- \(n\) = Number of audio features.

A smaller distance indicates a closer match to the target mood profile.

### 5.4 Similar Track Recommendation

The Similar Tracks feature recommends songs related to a track selected by the user.

It combines genre relevance and numerical audio-feature similarity.

**Techniques Used:**

**Cosine Similarity**

Cosine similarity compares the direction of two feature vectors and measures how similar their numerical representations are.

\[
\text{Cosine Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

A higher cosine similarity indicates that two tracks have more similar feature representations.

**Genre-Based Candidate Selection**

Genre information is used to prioritize relevant candidates and improve the relevance of recommendations.

**Artist Diversity**

The recommendation pipeline applies artist diversity so that the results do not consist entirely of songs from the same artist.

**Recommendation Workflow:**

1. The user searches for and selects a track.
2. The selected track's identifier is passed to the backend.
3. The recommendation engine retrieves the selected track's audio features.
4. Candidate tracks are compared using genre relevance and cosine similarity.
5. Recommendations are ranked and filtered.
6. Artist diversity is applied.
7. The final recommendations are returned to the frontend.

### 5.5 Personalized Recommendations – Made For You

The Made For You feature uses user interaction data to personalize recommendations.

The system incorporates user feedback into the recommendation pipeline.

**Personalization Signals:**

- Liked tracks.
- Disliked tracks.
- Previously rated tracks.
- Listening activity.

**Working:**

1. The backend retrieves the user's available feedback.
2. The recommendation pipeline generates a candidate set.
3. The personalization component adjusts the ranking based on user preferences.
4. Previously rated tracks can be excluded.
5. Artist diversity is applied to reduce repetitive recommendations.
6. The final personalized recommendations are returned.

The system also handles insufficient feedback by preserving the baseline recommendation results instead of forcing personalization when there is not enough user interaction data.

### 5.6 Explainable Recommendations

MoodTunes aims to make music recommendations more transparent.

Instead of presenting recommended songs without context, the application provides explanations based on similarities in musical characteristics.

These explanations can compare:

- Energy
- Danceability
- Valence
- Acousticness
- Tempo

This helps users understand the relationship between the selected track and the recommended tracks.

---

## 6. User Feedback and Listening History

User interaction plays an important role in the personalization process.

### Like and Dislike Feedback

- Users can like or dislike recommended tracks.
- Feedback is stored for the authenticated user.
- Existing feedback can be updated.
- The recommendation pipeline uses feedback to adjust future recommendations.

### Listening History

- Tracks played by users are recorded.
- Recently played tracks can be viewed in the application.
- Listening activity contributes to the user's music discovery experience.

### Saved Tracks

- Users can save tracks to their personal library.
- Saved tracks can be accessed later.

User-related data is managed through Supabase.

---

## 7. Explainability and Technical Concepts

The project brings together multiple machine learning and software engineering concepts.

| Concept | Application in MoodTunes |
|---|---|
| Unsupervised Learning | Exploring patterns in music through K-Means clustering |
| Feature Engineering | Preparing numerical audio features for recommendation |
| Feature Scaling | Transforming audio features to comparable ranges |
| Euclidean Distance | Measuring distance from target mood profiles |
| Cosine Similarity | Comparing numerical representations of tracks |
| Content-Based Filtering | Recommending tracks using their musical characteristics |
| Weighted Distance | Giving different importance to audio features |
| Recommendation Ranking | Ordering candidate tracks based on similarity and preferences |
| Personalization | Using user feedback to adjust recommendation rankings |
| Explainable Recommendations | Providing feature-based reasons for recommendations |
| REST APIs | Connecting the React frontend and FastAPI backend |
| Cloud Database | Persisting user-related data through Supabase |

---

## 8. Project Structure

```text
MoodTunes/
│
├── api/
│   └── main.py
│
├── data/
│   └── raw/
│       └── spotify_tracks_cleaned.csv
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── api.js
│   │   └── ...
│   ├── package.json
│   └── ...
│
├── models/
│   └── Saved ML models and preprocessing artifacts
│
├── notebooks/
│   └── ML experimentation notebooks
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── recommendation_engine.py
│   ├── personalized_recommender.py
│   ├── made_for_you_recommender.py
│   ├── dataset_loader.py
│   └── ...
│
├── tests/
│   ├── test_auth.py
│   ├── test_dataset_loader.py
│   ├── test_feedback.py
│   ├── test_personalization.py
│   └── test_personalized_recommender.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

The project is organized into separate frontend, backend, data-processing, machine-learning and testing components to keep application logic modular.

The raw dataset and generated model artifacts are managed separately from the main application source code.

---

## 9. Run the Project Locally

### Prerequisites

- Python 3.14
- Node.js and npm
- Git
- A Supabase project with the required database configuration

### Step 1: Clone the Repository

```bash
git clone https://github.com/riya1836/MoodTunes.git
cd MoodTunes
```

### Step 2: Set Up the Backend

Create a Python virtual environment:

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install the required dependencies:

```powershell
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables

Create a `.env` file in the project root.

```env
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_key
SUPABASE_SERVICE_ROLE_KEY=your_supabase_service_role_key
CORS_ORIGINS=http://localhost:5173
```

Replace the placeholders with the credentials from your Supabase project.

**Important:** Never commit `.env` files or expose the Supabase service-role key in frontend code or public repositories.

### Step 4: Start the Backend

From the project root:

```powershell
uvicorn api.main:app --reload
```

The FastAPI backend runs at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Step 5: Set Up the Frontend

Open a second terminal:

```powershell
cd frontend
npm install
```

Create a `.env` file inside the `frontend` directory:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

### Step 6: Start the Frontend

```powershell
npm run dev
```

Open the local URL displayed by Vite, usually:

```text
http://localhost:5173
```

The frontend and backend must both be running for the complete local application to work.

---

## 10. API Documentation

MoodTunes uses FastAPI to expose backend functionality to the frontend.

The backend provides APIs for application operations including:

- User authentication.
- Track search.
- Mood-based recommendations.
- Similar-track recommendations.
- Personalized recommendations.
- User feedback.
- Listening history.
- Saved music.

The interactive API documentation can be accessed locally at:

**http://127.0.0.1:8000/docs**

The deployed API documentation is available through the Render backend's `/docs` route.

---

## 11. Testing

MoodTunes uses **Pytest** for backend testing.

Run the automated test suite from the project root:

```powershell
python -m pytest tests/ -v
```

### Test Coverage

| Test Module | Area Tested |
|---|---|
| `test_auth.py` | User registration and login |
| `test_dataset_loader.py` | Dataset availability, download and checksum verification |
| `test_feedback.py` | Saving, updating, retrieving and deleting feedback |
| `test_personalization.py` | Feedback-based ranking, exclusion and artist diversity |
| `test_personalized_recommender.py` | Personalized recommendation pipeline |

**Latest verified result: 22 tests passed.**

---

## 12. Deployment

MoodTunes is deployed using separate services for the frontend, backend and database.

| Component | Platform | Responsibility |
|---|---|---|
| Frontend | Vercel | Hosts the React application |
| Backend | Render | Hosts the FastAPI application |
| Database | Supabase | Stores user-related application data |
| Authentication | Supabase Auth | Manages user authentication |

### Deployment Workflow

1. The source code is maintained in GitHub.
2. The React frontend is connected to Vercel.
3. The FastAPI backend is connected to Render.
4. Supabase provides cloud database and authentication services.
5. Environment variables configure the communication between the deployed services.

### Live Application

https://mood-tunes-hazel.vercel.app/

---

## 13. Current Limitations

- **Dataset Dependency:** Recommendation quality depends on the available metadata and audio features in the dataset.
- **Catalogue Coverage:** Recommendations are limited to tracks present in the available dataset.
- **Cold Start:** New users with little or no feedback initially receive baseline recommendations.
- **Feature-Based Recommendations:** Musical similarity is based on available numerical audio characteristics and metadata, rather than a complete understanding of lyrics or musical context.
- **Dataset Licensing:** The dataset's licensing and attribution requirements must be respected when using or redistributing the data.
- **Deployment Resources:** The backend uses a free-tier hosting configuration, which can introduce cold starts and resource constraints.

---

## 14. Future Scope

Potential improvements to MoodTunes include:

- Experimenting with hybrid recommendation approaches.
- Incorporating additional contextual signals into personalization.
- Evaluating recommendation quality using ranking metrics such as Precision@K, Recall@K and NDCG.
- Improving cold-start recommendations for new users.
- Exploring richer user preference representations.
- Expanding the music catalogue and metadata coverage.

---

## 15. Conclusion

MoodTunes demonstrates how machine learning concepts can be applied to a practical recommendation system.

The project combines unsupervised learning, feature engineering, content-based filtering, similarity analysis and user feedback to build a personalized music discovery experience.

Developing MoodTunes provided practical experience in building an end-to-end ML-powered application, from dataset preprocessing and model experimentation to backend API development, frontend integration, database management, testing and cloud deployment.

**Built with Python, Machine Learning, React and Supabase.**

---

**Repository:** https://github.com/riya1836/MoodTunes  
**Live Application:** https://mood-tunes-hazel.vercel.app/
