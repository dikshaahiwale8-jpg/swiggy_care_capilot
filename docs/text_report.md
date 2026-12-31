# Ticket text report

## Cleaning

| Original | Cleaned |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

Chosen technique: Porter stemming.

| Word | Stem (chosen) | Lemma |
|---|---|---|
| received | receiv | receive |
| solution | solut | solution |
| delivery | deliveri | delivery |

## Bag of Words and TF-IDF

| Matrix | Vocabulary | Shape | Zero cells (%) |
|---|---|---|---|
| Bag of Words | 170 | 900 x 170 | 96.13 |
| TF-IDF | 170 | 900 x 170 | 96.13 |

Ticket 0: "I was promised a refund but nothing has come back to my account, very disappointed!!!", term "refund".

- TF = 1 / 5 = 0.200000
- IDF = ln(900 / 129) = 1.942582
- TF-IDF = 0.200000 x 1.942582 = 0.388516
- tfidf_manual returns 0.388516

| Top term | Score |
|---|---|
| come | 0.7167 |
| promis | 0.5627 |
| account | 0.5225 |
| disappoint | 0.5079 |
| refund | 0.3885 |

## Class balance

| Category | Tickets |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

## Classifier 1: TF-IDF + logistic regression

| Category | Precision | Recall | F1 |
|---|---|---|---|
| app_or_account | 0.9032 | 0.9333 | 0.9180 |
| food_quality | 1.0000 | 0.9333 | 0.9655 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 |
| refund_status | 1.0000 | 0.9000 | 0.9474 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 |

Macro-F1: 0.9500

| True \ Predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## Classifier 2: embeddings + PyTorch network

| Category | Precision | Recall | F1 |
|---|---|---|---|
| app_or_account | 0.9375 | 1.0000 | 0.9677 |
| food_quality | 1.0000 | 0.9667 | 0.9831 |
| late_delivery | 1.0000 | 0.9333 | 0.9655 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 |
| refund_status | 0.9333 | 0.9333 | 0.9333 |
| wrong_or_missing_item | 0.9677 | 1.0000 | 0.9836 |

Macro-F1: 0.9722

| True \ Predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 30 | 0 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 28 | 0 | 1 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Setup: two linear layers with ReLU, dropout 0.3 (limits overfitting on a small data set), Adam with learning rate 0.001, 150 epochs.

| Epoch | Training loss |
|---|---|
| 10 | 1.6915 |
| 20 | 1.5239 |
| 30 | 1.3012 |
| 40 | 1.0489 |
| 50 | 0.7924 |
| 60 | 0.5848 |
| 70 | 0.4274 |
| 80 | 0.3352 |
| 90 | 0.2650 |
| 100 | 0.2187 |
| 110 | 0.1934 |
| 120 | 0.1670 |
| 130 | 0.1462 |
| 140 | 0.1369 |
| 150 | 0.1265 |

Train macro-F1: 0.9778. Test macro-F1: 0.9722.

## Comparison

| Category | TF-IDF + LR | Embeddings + network |
|---|---|---|
| app_or_account | 0.9180 | 0.9677 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9655 |
| payment_failure | 0.9677 | 1.0000 |
| refund_status | 0.9474 | 0.9333 |
| wrong_or_missing_item | 0.9508 | 0.9836 |
| Macro-F1 | 0.9500 | 0.9722 |

## Error analysis

| Classifier | Ticket | True | Predicted |
|---|---|---|---|
| Embeddings + network | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665 | late_delivery | refund_status |
| Embeddings + network | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item |
| Embeddings + network | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account |
| Embeddings + network | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status |
| Embeddings + network | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account |

Distinct wrong tickets listed: 5.

**Chosen for routing: Embeddings + network** (higher test macro-F1; this choice was made on the test set, which is a limitation).

## Why Porter stemming
Customers write the same idea in different forms, such as refund, refunded and refunds. Stemming merges these forms so the router treats them as one signal, and it is fast and needs no dictionary. Some stems are not real words, which is acceptable because customers never see them.

## Likely cause of each error (in the order of the table above)
1. Late order: the ticket also asks "where is my refund", a second complaint that pulled it to refund_status.
2. Money not returned: the ticket also reports a wrong item and a missing side, so item words outweighed the refund complaint.
3. Money not returned: the ticket also reports the app crashing, and the app words pulled it to app_or_account.
4. Cold food: the ticket also says a promised refund has not arrived, which overlaps with refund_status.
5. Slow delivery: the ticket also reports a promo code field not loading and a blank screen, which are app problems.

## Overfitting
Training loss fell from 1.6915 at epoch 10 to 0.1265 at epoch 150, so the network learned from the training data. Train macro-F1 (0.9778) is only 0.0056 above test macro-F1 (0.9722), which shows little sign of overfitting with dropout 0.3.

## Choice for routing
I choose the embeddings network: its macro-F1 is 0.9722 against 0.9500, and it scores higher in five of the six categories (TF-IDF is slightly better on refund_status). The test set is small (180 tickets), so this difference is only a few tickets.
