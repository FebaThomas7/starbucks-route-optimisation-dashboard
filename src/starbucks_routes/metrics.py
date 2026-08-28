import math


COST_PER_KM = 0.45
DRIVER_COST_PER_HOUR = 13.50
FIXED_STOP_COST = 2.00


def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the great-circle distance between two latitude/longitude points."""
    radius = 6371
    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)
    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)
    difference_lat = lat2 - lat1
    difference_lon = lon2 - lon1
    a = (
        math.sin(difference_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(difference_lon / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(a))


def create_distance_matrix(stores):
    """Build the point-to-point distance lookup used by every algorithm."""
    return [
        [
            haversine_distance(store_a.lat, store_a.lon, store_b.lat, store_b.lon)
            for store_b in stores
        ]
        for store_a in stores
    ]


def estimate_average_speed(store_a, store_b):
    """Use simple area rules to estimate delivery speed between two stops."""
    areas = {store_a.area, store_b.area}
    if "Central Abu Dhabi" in areas:
        return 35
    if "Yas Island" in areas:
        return 60
    if "Al Ain" in areas:
        return 75
    if "Ruwais / Western Region" in areas:
        return 80
    return 50


class RouteEvaluator:
    """Shared route scoring helper for distance, cost, and matrix checks."""

    def __init__(self, stores):
        self.stores = stores
        self.distance_matrix = create_distance_matrix(stores)

    def route_distance(self, route):
        """Return the full round-trip route distance in kilometres."""
        total_distance = 0
        for index, current_store in enumerate(route):
            next_store = route[(index + 1) % len(route)]
            total_distance += self.distance_matrix[current_store][next_store]
        return total_distance

    def leg_cost(self, from_store_index, to_store_index):
        """Estimate the delivery cost for one route leg."""
        distance = self.distance_matrix[from_store_index][to_store_index]
        from_store = self.stores[from_store_index]
        to_store = self.stores[to_store_index]
        average_speed = estimate_average_speed(from_store, to_store)
        time_hours = distance / average_speed
        vehicle_cost = distance * COST_PER_KM
        driver_cost = time_hours * DRIVER_COST_PER_HOUR
        return vehicle_cost + driver_cost

    def route_cost(self, route):
        """Return the full round-trip route cost including fixed stop charges."""
        total_cost = 0
        for index, current_store in enumerate(route):
            next_store = route[(index + 1) % len(route)]
            total_cost += self.leg_cost(current_store, next_store)
        return total_cost + len(route) * FIXED_STOP_COST

    def is_symmetric(self):
        """Check that the distance matrix is consistent both ways."""
        for i, row in enumerate(self.distance_matrix):
            for j, value in enumerate(row):
                if abs(value - self.distance_matrix[j][i]) > 0.0001:
                    return False
        return True
