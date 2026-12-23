-- Every model is scored inside the warehouse, by the same query, on the same hours.
create or replace view ml.errors as
select f.run_id, f.model, f.day, f.hour, h.price as actual, f.price as forecast,
       abs(h.price - f.price) as error,
       iff(f.low is null, null, iff(h.price between f.low and f.high, 1, 0)) as inside,
       -- pinball loss: rewards ranges that are narrow and still right
       iff(f.low is null, null,
           greatest(0.1 * (h.price - f.low),  -0.9 * (h.price - f.low))
         + greatest(0.5 * (h.price - f.price), -0.5 * (h.price - f.price))
         + greatest(0.9 * (h.price - f.high), -0.1 * (h.price - f.high))) / 3 as pinball
from ml.forecasts f
join mart.hours h on h.day = f.day and h.hour = f.hour;

create or replace view ml.monthly as
select run_id, model, date_trunc('month', day) as month, avg(error) as mae
from ml.errors
group by all;
