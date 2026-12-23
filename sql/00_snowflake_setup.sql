-- Run this ONCE in a Snowflake worksheet, as ACCOUNTADMIN. It creates a small, separate corner
-- for this project and a robot user that can touch nothing else.
use role accountadmin;

create warehouse if not exists chronorag_wh warehouse_size = xsmall auto_suspend = 60 auto_resume = true
    initially_suspended = true;
-- Safety net for your credits: stop at 5 credits a month
create resource monitor if not exists chronorag_limit with credit_quota = 5 frequency = monthly
    start_timestamp = immediately triggers on 100 percent do suspend_immediate;
alter warehouse chronorag_wh set resource_monitor = chronorag_limit;

create database if not exists chronorag;
create role if not exists chronorag_role;
grant usage on warehouse chronorag_wh to role chronorag_role;
grant usage, create schema on database chronorag to role chronorag_role;
grant usage on schema chronorag.public to role chronorag_role;
grant role chronorag_role to role sysadmin;

create user if not exists chronorag_bot type = service default_role = chronorag_role
    default_warehouse = chronorag_wh;
grant role chronorag_role to user chronorag_bot;

-- GitHub's servers have no fixed address, so this one user may sign in with a token from anywhere.
-- The token expires after 30 days and works only for the small role above.
create authentication policy if not exists chronorag.public.bot_policy
    authentication_methods = ('PROGRAMMATIC_ACCESS_TOKEN')
    pat_policy = (network_policy_evaluation = not_enforced);
alter user chronorag_bot set authentication policy chronorag.public.bot_policy;

-- Your account name for the GitHub secret SNOWFLAKE_ACCOUNT:
select current_organization_name() || '-' || current_account_name() as snowflake_account;

-- The last result shows token_secret ONCE. Paste it into the GitHub secret SNOWFLAKE_TOKEN, nowhere else.
alter user chronorag_bot add programmatic access token github role_restriction = 'CHRONORAG_ROLE' days_to_expiry = 30;
