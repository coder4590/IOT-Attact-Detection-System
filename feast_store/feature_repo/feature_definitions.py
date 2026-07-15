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
    timestamp_field="event_timestamp" # Add if you have time column
)

# Feature view
iot_features = FeatureView(
    name="iot_attack_features",
    entities=[iot_flow],
    ttl=timedelta(days=365),
    schema=[
    Field(name="flow_duration", dtype=Float32),
    Field(name="fwd_pkts_per_sec", dtype=Float32),
    Field(name="flow_pkts_per_sec", dtype=Float32),
    Field(name="fwd_header_size_max", dtype=Float32),
    Field(name="bwd_header_size_max", dtype=Float32),
    Field(name="flow_FIN_flag_count", dtype=Float32),
    Field(name="flow_SYN_flag_count", dtype=Float32),
    Field(name="flow_RST_flag_count", dtype=Float32),
    Field(name="fwd_URG_flag_count", dtype=Float32),
    Field(name="fwd_pkts_payload.min", dtype=Float32),
    Field(name="fwd_pkts_payload.avg", dtype=Float32),
    Field(name="fwd_pkts_payload.std", dtype=Float32),
    Field(name="bwd_pkts_payload.avg", dtype=Float32),
    Field(name="fwd_iat.min", dtype=Float32),
    Field(name="fwd_iat.avg", dtype=Float32),
    Field(name="fwd_iat.std", dtype=Float32),
    Field(name="bwd_iat.max", dtype=Float32),
    Field(name="bwd_iat.avg", dtype=Float32),
    Field(name="bwd_iat.std", dtype=Float32),
    Field(name="payload_bytes_per_second", dtype=Float32),
    Field(name="fwd_subflow_bytes", dtype=Float32),
    Field(name="active.avg", dtype=Float32),
    Field(name="active.std", dtype=Float32),
    Field(name="idle.avg", dtype=Float32),
    Field(name="idle.std", dtype=Float32),
    Field(name="fwd_init_window_size", dtype=Float32),
    Field(name="bwd_init_window_size", dtype=Float32),
    Field(name="fwd_last_window_size", dtype=Float32),
    Field(name="Log_Flow_Duration", dtype=Float32),
    Field(name="packet_rate_ratio", dtype=Float32),
    Field(name="estimated_total_packets", dtype=Float32)
    ],
    source=iot_source,
    online=True
)