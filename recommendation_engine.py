"""
University Housing Recommendation Engine
Hybrid: Content-Based Filtering + Collaborative Filtering
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. SYNTHETIC DATASET GENERATION
# ─────────────────────────────────────────────

def generate_dataset(n_users=100, n_hostels=30, seed=42):
    np.random.seed(seed)

    hostel_names = [
        "Legon Hall", "Commonwealth Hall", "Volta Hall", "Akuafo Hall",
        "Mensah Sarbah Hall", "Jubilee Hall", "Pentagon Hostel", "Unity Hostel",
        "Excellence Court", "Scholar's Inn", "Campus View Apartments",
        "Green Gate Hostel", "Sunrise Halls", "Prestige Suites", "Heritage Block",
        "Founders Hall", "Atlantic Residence", "Harmony Hostel", "Peak Apartments",
        "Valley View", "Royal Hostel", "Zenith Suites", "Pioneer Hall",
        "Galaxy Apartments", "Oasis Hostel", "Landmark Hall", "Summit Residences",
        "BlueSky Hostel", "Horizon Apartments", "Campus Elite"
    ][:n_hostels]

    accommodation_types = np.random.choice(['hostel', 'apartment', 'room'], n_hostels, p=[0.5, 0.3, 0.2])
    
    hostels = pd.DataFrame({
        'hostel_id': range(1, n_hostels + 1),
        'name': hostel_names,
        'type': accommodation_types,
        'price_per_month': np.random.randint(200, 1200, n_hostels),
        'distance_to_campus_km': np.round(np.random.uniform(0.1, 5.0, n_hostels), 2),
        'wifi': np.random.choice([0, 1], n_hostels, p=[0.2, 0.8]),
        'laundry': np.random.choice([0, 1], n_hostels, p=[0.3, 0.7]),
        'gym': np.random.choice([0, 1], n_hostels, p=[0.6, 0.4]),
        'cafeteria': np.random.choice([0, 1], n_hostels, p=[0.4, 0.6]),
        'security_24h': np.random.choice([0, 1], n_hostels, p=[0.2, 0.8]),
        'quiet_zone': np.random.choice([0, 1], n_hostels, p=[0.5, 0.5]),
        'social_spaces': np.random.choice([0, 1], n_hostels, p=[0.4, 0.6]),
        'private_bathroom': np.random.choice([0, 1], n_hostels, p=[0.4, 0.6]),
        'shared_rooms_available': np.random.choice([0, 1], n_hostels, p=[0.3, 0.7]),
        'max_occupancy': np.random.choice([1, 2, 4, 6], n_hostels),
        'rating_avg': np.round(np.random.uniform(2.5, 5.0, n_hostels), 1),
        'total_reviews': np.random.randint(5, 200, n_hostels),
    })

    courses = ['Computer Science', 'Medicine', 'Engineering', 'Law', 'Business', 'Arts', 'Sciences']
    schedule_types = ['morning_heavy', 'afternoon_heavy', 'evening_classes', 'balanced']

    users = pd.DataFrame({
        'user_id': range(1, n_users + 1),
        'budget': np.random.randint(150, 1300, n_users),
        'max_distance_km': np.round(np.random.uniform(0.5, 6.0, n_users), 1),
        'course': np.random.choice(courses, n_users),
        'schedule_type': np.random.choice(schedule_types, n_users),
        'prefers_quiet': np.random.choice([0, 1], n_users),
        'prefers_social': np.random.choice([0, 1], n_users),
        'prefers_private': np.random.choice([0, 1], n_users),
        'prefers_shared': np.random.choice([0, 1], n_users),
        'needs_wifi': np.random.choice([0, 1], n_users, p=[0.1, 0.9]),
        'needs_gym': np.random.choice([0, 1], n_users, p=[0.6, 0.4]),
        'needs_cafeteria': np.random.choice([0, 1], n_users, p=[0.4, 0.6]),
        'year_of_study': np.random.randint(1, 5, n_users),
    })

    # Generate ratings (sparse matrix - not all users rate all hostels)
    ratings_list = []
    for user_id in range(1, n_users + 1):
        n_rated = np.random.randint(2, 12)
        rated_hostels = np.random.choice(range(1, n_hostels + 1), n_rated, replace=False)
        for hostel_id in rated_hostels:
            rating = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.20, 0.35, 0.30])
            ratings_list.append({'user_id': user_id, 'hostel_id': hostel_id, 'rating': rating})

    ratings = pd.DataFrame(ratings_list)
    return users, hostels, ratings


# ─────────────────────────────────────────────
# 2. CONTENT-BASED FILTERING
# ─────────────────────────────────────────────

class ContentBasedFilter:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.hostel_features = None
        self.hostel_matrix = None
        self.hostels_df = None

    def fit(self, hostels_df):
        self.hostels_df = hostels_df.copy()
        
        feature_cols = [
            'price_per_month', 'distance_to_campus_km',
            'wifi', 'laundry', 'gym', 'cafeteria', 'security_24h',
            'quiet_zone', 'social_spaces', 'private_bathroom', 'shared_rooms_available'
        ]
        
        features = hostels_df[feature_cols].values.astype(float)
        self.hostel_matrix = self.scaler.fit_transform(features)
        self.feature_cols = feature_cols
        return self

    def build_user_profile(self, user: dict) -> np.ndarray:
        """Convert user preferences into a hostel feature vector."""
        profile = np.zeros(len(self.feature_cols))
        col_map = {col: i for i, col in enumerate(self.feature_cols)}

        # Normalize budget to [0,1] range matching scaler
        budget_norm = user.get('budget', 500) / 1200.0
        profile[col_map['price_per_month']] = budget_norm

        dist_norm = user.get('max_distance_km', 3.0) / 5.0
        profile[col_map['distance_to_campus_km']] = dist_norm

        # Map preferences
        profile[col_map['wifi']] = 1.0 if user.get('needs_wifi') else 0.5
        profile[col_map['gym']] = 1.0 if user.get('needs_gym') else 0.0
        profile[col_map['cafeteria']] = 1.0 if user.get('needs_cafeteria') else 0.0
        profile[col_map['quiet_zone']] = 1.0 if user.get('prefers_quiet') else 0.0
        profile[col_map['social_spaces']] = 1.0 if user.get('prefers_social') else 0.0
        profile[col_map['private_bathroom']] = 1.0 if user.get('prefers_private') else 0.0
        profile[col_map['shared_rooms_available']] = 1.0 if user.get('prefers_shared') else 0.0
        profile[col_map['security_24h']] = 0.8
        profile[col_map['laundry']] = 0.6

        return profile

    def recommend(self, user: dict, top_n=10) -> pd.DataFrame:
        user_profile = self.build_user_profile(user)
        similarities = cosine_similarity([user_profile], self.hostel_matrix)[0]

        results = self.hostels_df.copy()
        results['cb_score'] = similarities

        # Hard filter: budget constraint
        budget = user.get('budget', 9999)
        results = results[results['price_per_month'] <= budget]

        # Hard filter: distance constraint
        max_dist = user.get('max_distance_km', 999)
        results = results[results['distance_to_campus_km'] <= max_dist]

        return results.nlargest(top_n, 'cb_score')


# ─────────────────────────────────────────────
# 3. COLLABORATIVE FILTERING (KNN + Matrix)
# ─────────────────────────────────────────────

class CollaborativeFilter:
    def __init__(self, n_neighbors=10):
        self.n_neighbors = n_neighbors
        self.model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=n_neighbors)
        self.user_item_matrix = None
        self.user_ids = None
        self.hostel_ids = None

    def fit(self, ratings_df):
        self.user_item_matrix = ratings_df.pivot_table(
            index='user_id', columns='hostel_id', values='rating'
        ).fillna(0)
        
        self.user_ids = self.user_item_matrix.index.tolist()
        self.hostel_ids = self.user_item_matrix.columns.tolist()
        
        sparse_matrix = csr_matrix(self.user_item_matrix.values)
        self.model.fit(sparse_matrix)
        return self

    def recommend(self, user_id: int, top_n=10) -> pd.DataFrame:
        if user_id not in self.user_ids:
            return pd.DataFrame()  # cold start

        user_idx = self.user_ids.index(user_id)
        user_vector = self.user_item_matrix.iloc[user_idx].values.reshape(1, -1)

        distances, indices = self.model.kneighbors(user_vector)
        
        # Aggregate neighbor ratings
        neighbor_ratings = np.zeros(len(self.hostel_ids))
        weights_sum = np.zeros(len(self.hostel_ids))

        for dist, idx in zip(distances[0][1:], indices[0][1:]):
            similarity = 1 - dist
            neighbor_vec = self.user_item_matrix.iloc[idx].values
            already_rated = self.user_item_matrix.iloc[user_idx].values > 0
            neighbor_ratings += similarity * neighbor_vec * (~already_rated)
            weights_sum += similarity * (~already_rated)

        weights_sum = np.where(weights_sum == 0, 1, weights_sum)
        predicted_ratings = neighbor_ratings / weights_sum

        scores_df = pd.DataFrame({
            'hostel_id': self.hostel_ids,
            'cf_score': predicted_ratings
        })
        
        # Exclude already rated
        rated = self.user_item_matrix.iloc[user_idx]
        rated_ids = [hid for hid in self.hostel_ids if rated[hid] > 0]
        scores_df = scores_df[~scores_df['hostel_id'].isin(rated_ids)]
        
        return scores_df.nlargest(top_n, 'cf_score')


# ─────────────────────────────────────────────
# 4. COLD START HANDLER
# ─────────────────────────────────────────────

class ColdStartHandler:
    """For new users with no rating history, use content-based + popularity."""
    
    def __init__(self, hostels_df, ratings_df):
        self.hostels_df = hostels_df
        
        popularity = ratings_df.groupby('hostel_id').agg(
            popularity_score=('rating', 'mean'),
            review_count=('rating', 'count')
        ).reset_index()
        popularity['popularity_score'] = (
            popularity['popularity_score'] * np.log1p(popularity['review_count'])
        )
        scaler = MinMaxScaler()
        popularity['popularity_score'] = scaler.fit_transform(
            popularity[['popularity_score']]
        )
        self.popularity = popularity

    def recommend(self, user: dict, cb_filter: ContentBasedFilter, top_n=5):
        cb_recs = cb_filter.recommend(user, top_n=20)
        merged = cb_recs.merge(self.popularity, on='hostel_id', how='left')
        merged['popularity_score'] = merged['popularity_score'].fillna(0)
        merged['cold_start_score'] = 0.6 * merged['cb_score'] + 0.4 * merged['popularity_score']
        return merged.nlargest(top_n, 'cold_start_score')


# ─────────────────────────────────────────────
# 5. HYBRID RECOMMENDER
# ─────────────────────────────────────────────

class HybridRecommender:
    def __init__(self, cb_weight=0.45, cf_weight=0.55):
        self.cb_weight = cb_weight
        self.cf_weight = cf_weight
        self.cb_filter = ContentBasedFilter()
        self.cf_filter = CollaborativeFilter()
        self.cold_start = None
        self.hostels_df = None
        self.scaler = MinMaxScaler()

    def fit(self, users_df, hostels_df, ratings_df):
        self.hostels_df = hostels_df
        self.cb_filter.fit(hostels_df)
        self.cf_filter.fit(ratings_df)
        self.cold_start = ColdStartHandler(hostels_df, ratings_df)
        self.ratings_df = ratings_df
        return self

    def _explain(self, hostel: pd.Series, user: dict) -> list:
        reasons = []
        if hostel['price_per_month'] <= user.get('budget', 9999):
            reasons.append(f"Within budget (GH₵{hostel['price_per_month']}/mo)")
        if hostel['distance_to_campus_km'] <= 1.5:
            reasons.append(f"Very close to campus ({hostel['distance_to_campus_km']}km)")
        elif hostel['distance_to_campus_km'] <= user.get('max_distance_km', 5):
            reasons.append(f"Acceptable distance ({hostel['distance_to_campus_km']}km)")
        if hostel.get('wifi') and user.get('needs_wifi'):
            reasons.append("Has reliable WiFi")
        if hostel.get('quiet_zone') and user.get('prefers_quiet'):
            reasons.append("Quiet study environment")
        if hostel.get('social_spaces') and user.get('prefers_social'):
            reasons.append("Great social atmosphere")
        if hostel.get('private_bathroom') and user.get('prefers_private'):
            reasons.append("Ensuite private bathroom")
        if hostel.get('gym') and user.get('needs_gym'):
            reasons.append("On-site gym")
        if hostel.get('cafeteria') and user.get('needs_cafeteria'):
            reasons.append("In-house cafeteria")
        if hostel.get('rating_avg', 0) >= 4.5:
            reasons.append(f"Highly rated ({hostel['rating_avg']}⭐)")
        if not reasons:
            reasons.append("Matches your general preferences")
        return reasons

    def recommend(self, user_id: int, user_prefs: dict, top_n=5) -> list:
        # Check if returning user
        known_user = user_id in self.cf_filter.user_ids

        cb_recs = self.cb_filter.recommend(user_prefs, top_n=20)
        cb_scores = dict(zip(cb_recs['hostel_id'], cb_recs['cb_score']))

        if known_user:
            cf_recs = self.cf_filter.recommend(user_id, top_n=20)
            cf_scores = dict(zip(cf_recs['hostel_id'], cf_recs['cf_score']))
            
            # Normalize CF scores
            if cf_scores:
                max_cf = max(cf_scores.values()) or 1
                cf_scores = {k: v / max_cf for k, v in cf_scores.items()}
        else:
            cf_scores = {}

        all_hostels = set(cb_scores.keys()) | set(cf_scores.keys())
        hybrid_scores = []

        for hid in all_hostels:
            cb = cb_scores.get(hid, 0)
            cf = cf_scores.get(hid, 0)

            if known_user:
                score = self.cb_weight * cb + self.cf_weight * cf
                method = "Hybrid (CB + CF)"
            else:
                score = cb  # cold start: CB + popularity handled separately
                method = "Content-Based (New User)"

            hybrid_scores.append({'hostel_id': hid, 'hybrid_score': score, 'cb_score': cb, 'cf_score': cf, 'method': method})

        scores_df = pd.DataFrame(hybrid_scores).merge(self.hostels_df, on='hostel_id')
        
        # Re-apply budget/distance filters
        budget = user_prefs.get('budget', 9999)
        max_dist = user_prefs.get('max_distance_km', 999)
        scores_df = scores_df[scores_df['price_per_month'] <= budget]
        scores_df = scores_df[scores_df['distance_to_campus_km'] <= max_dist]

        top = scores_df.nlargest(top_n, 'hybrid_score')

        if len(top) < top_n and not known_user:
            # Fall back to cold-start popularity boost
            cold_recs = self.cold_start.recommend(user_prefs, self.cb_filter, top_n=top_n)
            top = cold_recs.rename(columns={'cold_start_score': 'hybrid_score'})
            top['method'] = 'Cold-Start (Popularity + CB)'

        results = []
        for rank, (_, row) in enumerate(top.iterrows(), 1):
            hostel_full = self.hostels_df[self.hostels_df['hostel_id'] == row['hostel_id']].iloc[0]
            results.append({
                'rank': rank,
                'hostel_id': int(row['hostel_id']),
                'name': row['name'],
                'type': row['type'],
                'price_per_month': int(row['price_per_month']),
                'distance_to_campus_km': float(row['distance_to_campus_km']),
                'rating_avg': float(row['rating_avg']),
                'hybrid_score': round(float(row['hybrid_score']), 4),
                'cb_score': round(float(row.get('cb_score', 0)), 4),
                'cf_score': round(float(row.get('cf_score', 0)), 4),
                'method': row.get('method', 'Hybrid'),
                'facilities': {
                    'wifi': bool(hostel_full['wifi']),
                    'gym': bool(hostel_full['gym']),
                    'cafeteria': bool(hostel_full['cafeteria']),
                    'laundry': bool(hostel_full['laundry']),
                    'security_24h': bool(hostel_full['security_24h']),
                    'quiet_zone': bool(hostel_full['quiet_zone']),
                    'social_spaces': bool(hostel_full['social_spaces']),
                    'private_bathroom': bool(hostel_full['private_bathroom']),
                },
                'reasons': self._explain(hostel_full, user_prefs)
            })

        return results


# ─────────────────────────────────────────────
# 6. MAIN PIPELINE
# ─────────────────────────────────────────────

def run_demo():
    print("=" * 60)
    print("  UNIVERSITY HOUSING RECOMMENDATION SYSTEM")
    print("=" * 60)

    print("\n[1] Generating dataset...")
    users, hostels, ratings = generate_dataset(n_users=100, n_hostels=30)
    print(f"    Users: {len(users)} | Hostels: {len(hostels)} | Ratings: {len(ratings)}")

    print("\n[2] Training hybrid model...")
    recommender = HybridRecommender(cb_weight=0.45, cf_weight=0.55)
    recommender.fit(users, hostels, ratings)
    print("    Model trained successfully.")

    # ── Demo: Returning Student ──
    test_user_id = 5
    test_user = users[users['user_id'] == test_user_id].iloc[0].to_dict()
    
    print(f"\n[3] Recommendations for RETURNING Student (ID: {test_user_id})")
    print(f"    Budget: GH₵{test_user['budget']}/mo | Max Distance: {test_user['max_distance_km']}km")
    print(f"    Preferences: Quiet={test_user['prefers_quiet']}, Social={test_user['prefers_social']}, Private={test_user['prefers_private']}")
    print()

    recs = recommender.recommend(test_user_id, test_user, top_n=5)
    for r in recs:
        print(f"  #{r['rank']} {r['name']} ({r['type'].upper()})")
        print(f"      Score: {r['hybrid_score']:.4f} | CB: {r['cb_score']:.4f} | CF: {r['cf_score']:.4f}")
        print(f"      Price: GH₵{r['price_per_month']}/mo | Distance: {r['distance_to_campus_km']}km | Rating: {r['rating_avg']}⭐")
        print(f"      Method: {r['method']}")
        print(f"      Why: {' | '.join(r['reasons'])}")
        print()

    # ── Demo: New Student (Cold Start) ──
    new_user_id = 9999
    new_user_prefs = {
        'budget': 600,
        'max_distance_km': 2.0,
        'prefers_quiet': 1,
        'prefers_social': 0,
        'prefers_private': 1,
        'prefers_shared': 0,
        'needs_wifi': 1,
        'needs_gym': 0,
        'needs_cafeteria': 1,
    }

    print(f"\n[4] Recommendations for NEW Student (Cold Start)")
    print(f"    Budget: GH₵{new_user_prefs['budget']}/mo | Max Distance: {new_user_prefs['max_distance_km']}km")
    print(f"    Preferences: Quiet=1, Private=1, WiFi=1, Cafeteria=1")
    print()

    cold_recs = recommender.recommend(new_user_id, new_user_prefs, top_n=5)
    for r in cold_recs:
        print(f"  #{r['rank']} {r['name']} ({r['type'].upper()})")
        print(f"      Score: {r['hybrid_score']:.4f} | Method: {r['method']}")
        print(f"      Price: GH₵{r['price_per_month']}/mo | Distance: {r['distance_to_campus_km']}km | Rating: {r['rating_avg']}⭐")
        print(f"      Why: {' | '.join(r['reasons'])}")
        print()

    return users, hostels, ratings, recommender


if __name__ == "__main__":
    run_demo()
