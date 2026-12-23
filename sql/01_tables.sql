-- Raw data exactly as downloaded, one row per hour, in UTC
create schema if not exists raw;
create schema if not exists mart;
create schema if not exists ml;

create table if not exists raw.hourly (
    ts_utc      timestamp_ntz not null,
    price       number(10, 2),   -- EUR per MWh, set by the day-ahead auction
    load_mw     number(10, 2),   -- the rest are forecasts published the day before
    solar_mw    number(10, 2),
    wind_on_mw  number(10, 2),
    wind_off_mw number(10, 2)
);

create table if not exists ml.forecasts (
    run_id     varchar not null,
    model      varchar not null,
    day        date    not null,
    hour       int     not null,
    low        float,            -- 10% quantile
    price      float   not null, -- the forecast itself (median)
    high       float             -- 90% quantile
);
