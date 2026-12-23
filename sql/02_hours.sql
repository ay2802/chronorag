-- One row per German local hour. Always 24 hours a day: the clock change in autumn gives two
-- 02:00 hours, which are averaged; the one missing in spring is filled from its neighbours.
create or replace view mart.hours as
with local_time as (
    select convert_timezone('UTC', 'Europe/Berlin', ts_utc) as ts,
           price, load_mw, solar_mw, wind_on_mw + wind_off_mw as wind_mw
    from raw.hourly
    qualify row_number() over (partition by ts_utc order by price) = 1
),
per_hour as (
    select ts::date as day, hour(ts) as hour,
           avg(price) as price, avg(load_mw) as load_mw, avg(solar_mw) as solar_mw, avg(wind_mw) as wind_mw
    from local_time
    group by 1, 2
),
grid as (
    select d.day, h.hour
    from (select distinct day from per_hour) d
    cross join (select distinct hour from per_hour) h
),
filled as (
    select g.day, g.hour,
        coalesce(p.price,    (lag(p.price)    over (order by g.day, g.hour) + lead(p.price)    over (order by g.day, g.hour)) / 2) as price,
        coalesce(p.load_mw,  (lag(p.load_mw)  over (order by g.day, g.hour) + lead(p.load_mw)  over (order by g.day, g.hour)) / 2) as load_mw,
        coalesce(p.solar_mw, (lag(p.solar_mw) over (order by g.day, g.hour) + lead(p.solar_mw) over (order by g.day, g.hour)) / 2) as solar_mw,
        coalesce(p.wind_mw,  (lag(p.wind_mw)  over (order by g.day, g.hour) + lead(p.wind_mw)  over (order by g.day, g.hour)) / 2) as wind_mw
    from grid g
    left join per_hour p on p.day = g.day and p.hour = g.hour
)
select day, hour, price, load_mw, solar_mw, wind_mw,
       load_mw - solar_mw - wind_mw as residual_mw  -- what coal and gas must supply: the main price driver
from filled;
