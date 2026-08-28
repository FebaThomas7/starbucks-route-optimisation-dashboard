from dataclasses import dataclass


@dataclass(frozen=True)
class MallStop:
    name: str
    lat: float
    lon: float
    area: str
    color: str
    store_count: int = 1
    emirate: str = "Abu Dhabi"


@dataclass(frozen=True)
class Warehouse:
    name: str
    lat: float
    lon: float
    emirate: str
    area: str
