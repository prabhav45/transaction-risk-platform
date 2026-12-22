package com.riskplatform.alerts;

import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;

/**
 * One payment with its features, as the pipeline computes them. Field names
 * match the Python scoring API exactly, so it can be passed straight through.
 * Null amount_vs_avg values mean "no history", which the model uses.
 */
public record Payment(
        @JsonProperty("transaction_id") @NotBlank String transactionId,
        @JsonProperty("payment_format") @NotBlank String paymentFormat,
        @JsonProperty("payment_currency") @NotBlank String paymentCurrency,
        @JsonProperty("amount_paid") @NotNull @Positive Double amountPaid,
        @JsonProperty("sent_count_1h") @NotNull @Min(0) Integer sentCount1h,
        @JsonProperty("sent_count_24h") @NotNull @Min(0) Integer sentCount24h,
        @JsonProperty("amount_vs_avg") Double amountVsAvg,
        @JsonProperty("is_new_receiver") @NotNull @Min(0) @Max(1) Integer isNewReceiver,
        @JsonProperty("is_cross_currency") @NotNull @Min(0) @Max(1) Integer isCrossCurrency,
        @JsonProperty("received_count_24h") @NotNull @Min(0) Integer receivedCount24h,
        @JsonProperty("received_unique_senders_24h") @NotNull @Min(0) Integer receivedUniqueSenders24h,
        @JsonProperty("received_amount_vs_avg") Double receivedAmountVsAvg) {
}
