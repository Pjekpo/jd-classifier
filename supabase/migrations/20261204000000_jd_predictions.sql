-- Prediction log for the Job Description Classifier API.
-- Only the API writes here, using the project's secret (service role) key.
-- RLS is on with no policies, so the public anon/publishable key cannot read or write.

create table if not exists public.jd_predictions (
    id               bigint generated always as identity primary key,
    created_at       timestamptz not null default now(),
    model_version    text        not null,
    predicted_label  text        not null,
    confidence       real        not null check (confidence between 0 and 1),
    probabilities    jsonb       not null,
    title            text,
    source           text,
    text_chars       integer     not null,
    text_sha256      text        not null,
    input_text       text,
    latency_ms       real,
    -- Filled in by hand later. Turns the log into new labelled training data.
    true_label       text check (true_label in ('software_engineering', 'data_bi', 'ai_ml',
                                                'qa_test', 'devops_cloud', 'it_support'))
);

alter table public.jd_predictions enable row level security;

create index if not exists jd_predictions_created_at_idx on public.jd_predictions (created_at desc);
create index if not exists jd_predictions_label_idx on public.jd_predictions (predicted_label);

-- Monitoring view: daily volume, label mix and confidence, to spot drift.
create or replace view public.jd_prediction_daily
with (security_invoker = true) as
select
    date_trunc('day', created_at)::date as day,
    model_version,
    predicted_label,
    count(*)                            as predictions,
    round(avg(confidence)::numeric, 3)  as avg_confidence,
    count(*) filter (where confidence < 0.5) as low_confidence
from public.jd_predictions
group by 1, 2, 3;

-- Accuracy on the rows labelled so far.
create or replace view public.jd_prediction_accuracy
with (security_invoker = true) as
select
    model_version,
    count(*)                                              as labelled,
    round(avg((predicted_label = true_label)::int)::numeric, 3) as accuracy
from public.jd_predictions
where true_label is not null
group by 1;
