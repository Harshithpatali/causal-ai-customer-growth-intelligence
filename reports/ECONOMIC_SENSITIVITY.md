# Economic sensitivity and business interpretation

The Decision Intelligence page takes the frozen policy's randomized-holdout IPW spend values for the targeting policy, email-everyone and email-nobody. It translates the same per-eligible-customer values using explicit contribution-margin and contact-cost assumptions:

- Targeting vs no-email = (targeting spend value − no-email spend value) × margin − targeting contact rate × contact cost.
- Email-everyone vs no-email = (everyone spend value − no-email spend value) × margin − contact cost.
- Targeting vs email-everyone is the difference between those scenarios.

The sensitivity grid varies margins and contact costs without mixing IPW and doubly robust value scales. Results are assumption-based point scenarios. They do not account for uncertainty in the financial inputs, full model-selection uncertainty or costs absent from the dataset; they are not realized accounting profit.

Do not promote a targeting policy because one cell in the grid is positive. Promotion requires randomized evidence of positive incremental contribution against relevant comparators and finance-approved economic inputs. The current historical policy test was not promoted.
