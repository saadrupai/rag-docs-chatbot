# Acme Cloud Billing and Operations FAQ

This FAQ covers invoices, payment methods, outages and migrations. Acme Cloud is fictional.

## Invoices and payment methods

Invoices are issued on the first day of each billing cycle and emailed to the account owner. You can download past invoices as PDF from Billing → Invoices. Acme Cloud accepts Visa, Mastercard and American Express cards. Enterprise customers can also pay by bank transfer with net-30 terms. We do not accept PayPal or cryptocurrency.

If a card payment fails, we retry it three times over seven days and email the account owner after each attempt. Databases are suspended, not deleted, if payment is still missing after 14 days, and data is kept for a further 30 days.

## Changing plans

You can upgrade from Starter to Pro at any time from the billing page; the price difference for the current month is charged immediately and prorated by day. Downgrades take effect at the start of the next billing cycle so that no paid features are removed mid-cycle.

## Outages and status

Live system status and incident history are published at status.acme-cloud.example. During an incident, updates are posted at least every 30 minutes until it is resolved. A written post-incident report is published within five business days for any incident lasting more than one hour.

Customers on the Enterprise plan receive service credits when monthly uptime falls below the 99.99% SLA: 10% of the monthly fee below 99.99%, and 25% below 99.9%.

## Migrations

Acme Cloud can import an existing PostgreSQL or MySQL database. The migration assistant copies the data while the source stays online, then switches over with typically less than one minute of downtime. Migrations from databases larger than 500 GB are handled by the support team and should be booked at least three days in advance.

## Data export and account closure

You can export a full logical backup of any database at any time from the dashboard. When you close your account, all databases and backups are permanently deleted after 30 days. Deletion cannot be undone, so export anything you need first.
