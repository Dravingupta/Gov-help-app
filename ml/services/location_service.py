from math import radians, cos, sin, asin, sqrt

class LocationService:
    def __init__(self, max_distance_meters=50):
        self.max_distance_meters = max_distance_meters

    def haversine(self, lat1, lon1, lat2, lon2):
        """
        Calculate the great circle distance between two points 
        on the earth (specified in decimal degrees)
        """
        # convert decimal degrees to radians 
        lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])

        # haversine formula 
        dlon = lon2 - lon1 
        dlat = lat2 - lat1 
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a)) 
        r = 6371 # Radius of earth in kilometers. Use 3956 for miles
        return c * r * 1000 # convert to meters

    def verify_location(self, lat1, lon1, lat2, lon2):
        distance = self.haversine(lat1, lon1, lat2, lon2)
        
        # Calculate score based on distance
        # 0 meters -> 100 score
        # 50 meters -> 0 score (linear decay for simplicity, or sigmoid)
        if distance > self.max_distance_meters:
            score = 0
        else:
            score = 100 * (1 - (distance / self.max_distance_meters))
            
        return {
            "distance": distance,
            "score": round(max(0, score), 2),
            "valid": distance <= self.max_distance_meters
        }
