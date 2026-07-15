from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64, String
from datetime import timedelta

# Entity: each network flow is a unique event
iot_flow = Entity(
    name="flow_id",
    join_keys=["flow_id"],
    description="Unique network flow identifier"
)

# Data source for offline store
iot_source = FileSource(
    path="data/RT_IOT2022.parquet",
    timestamp_field="timestamp"  # Add if you have time column
)

# Feature view
iot_features = FeatureView(
    name="iot_attack_features",
    entities=[iot_flow],
    ttl=timedelta(days=365),
    schema=[
        Field(name="flow_duration", dtype=Float32),
        Field(name="fwd_pkts_tot", dtype=Float32),
        Field(name="bwd_pkts_tot", dtype=Float32),
        Field(name="fwd_pkts_per_sec", dtype=Float32),
        Field(name="down_up_ratio", dtype=Float32),
        Field(name="proto", dtype=String),
        Field(name="service", dtype=String),
        # Add other features from your 29 columns
    ],
    source=iot_source,
    online=True
)