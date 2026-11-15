# Acme Cloud Customer Handbook

Acme Cloud is a fictional managed database hosting company used for this demo.

## Plans and pricing

Acme Cloud offers three plans. The Starter plan costs $19 per month and includes one database, 10 GB storage and daily backups. The Pro plan costs $79 per month and includes five databases, 100 GB storage, point-in-time recovery and priority email support. The Enterprise plan is custom priced and adds single sign-on (SSO), a 99.99% uptime SLA and a dedicated account manager.

Annual billing gives a 20% discount on Starter and Pro. All prices are in US dollars and exclude local taxes.

## Refund policy

New customers can request a full refund within 14 days of their first payment, no questions asked. After 14 days, monthly plans are not refunded but you can cancel at any time and keep access until the end of the paid period. Annual plans cancelled after 14 days receive a prorated refund for unused full months. Refunds are processed within 5 business days to the original payment method.

## Security

All data is encrypted at rest with AES-256 and in transit with TLS 1.3. Backups are stored in a separate region and encrypted with keys managed in a hardware security module. Acme Cloud is SOC 2 Type II certified. Single sign-on (SSO) with SAML and OIDC is available on the Enterprise plan only. Two-factor authentication is available on all plans and strongly recommended.

## Regions and limits

Databases can be deployed in US East (Virginia), EU West (Frankfurt) and Asia Pacific (Singapore). The public API is rate limited to 100 requests per minute per API key on Starter and 1,000 requests per minute on Pro and Enterprise. If you exceed the limit the API returns HTTP 429 with a Retry-After header.

## API keys

API keys are created in Settings → API Keys. Each key can be scoped to read-only or read-write. Keys are shown only once when created, so store them in a secret manager. You can rotate a key at any time; the old key keeps working for 24 hours to allow zero-downtime rotation.

## Support

Starter customers get community and email support with a 48-hour response target. Pro customers get priority email support with an 8-hour response target. Enterprise customers get 24/7 phone support and a 1-hour response target for critical incidents. Support is reached at the in-app chat or support@acme-cloud.example.
