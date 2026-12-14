# Zomato Order Intelligence Platform

End-to-end machine learning system for delivery-time (ETA) prediction, cancellation-risk scoring, customer segmentation, anomaly detection, restaurant recommendation, and guardrail-protected support assistance.

## Dataset Data Dictionary

### `data/orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| `order_id` | Unique order identifier |
| `customer_id` | Foreign key joining to `customers.csv` |
| `restaurant_id` | Foreign key joining to `restaurants.csv` |
| `order_ts` | Order timestamp stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | Delivery city with inconsistent case, stray spaces, and the spelling `"Bangalore"` |
| `items` | Number of items in the order |
| `order_value_inr` | Basket value in Indian Rupees (some rows stored as text such as `INR 1,240`) |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Number of active orders already assigned to the rider |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or literal text `NA`) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary indicator (`0`/`1`) of whether a promo code was applied |
| `delivery_time_min` | Actual delivery duration in minutes (target of Part B, Stage 1) |
| `cancelled` | Binary order cancellation outcome (`0`/`1`, target of Part B, Stage 2) |
| `refund_issued` | Binary post-outcome refund flag (`0`/`1`, recorded after order outcome) |

### Other Dataset Files

- `data/restaurants.csv`: Restaurant metadata (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` from 1 to 3).
- `data/customers.csv`: Customer profiles (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`) containing three latent behavioural segments used in Part C.
- `data/interactions.csv`: Separate user-restaurant rating panel (`user_id`, `restaurant_id`, `rating` from 1 to 5; `user_id` is distinct from `customer_id`).
- `data/tickets.csv`: Customer support tickets (`ticket_id`, `text`, `category` across six support categories).
- `data/help_center.json` & `data/golden_set.json`: 18 policy documents (`doc_id`, `text`) and 16 evaluation questions with `expected_doc_id`.
- `data/anomaly_truth.csv`: Ground-truth `order_id` list of 120 injected abnormal baskets (25–39 items, INR 14,000–40,000) used only for scoring anomaly detectors in Part C.