package com.riskplatform.alerts;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

/** What the Python scoring API returns for one payment. */
public record ScoreResult(
        @JsonProperty("transaction_id") String transactionId,
        @JsonProperty("score") double score,
        @JsonProperty("flagged") boolean flagged,
        @JsonProperty("reasons") List<String> reasons,
        @JsonProperty("model_version") String modelVersion) {
}
