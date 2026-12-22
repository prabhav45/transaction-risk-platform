package com.riskplatform.alerts;

import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import java.time.Instant;
import java.util.List;
import java.util.NoSuchElementException;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/** HTTP endpoints. Requests and responses use snake_case, like the Python API. */
@RestController
public class AlertController {

    private final AlertService service;

    public AlertController(AlertService service) {
        this.service = service;
    }

    public record PaymentResponse(
            @JsonProperty("transaction_id") String transactionId,
            @JsonProperty("score") double score,
            @JsonProperty("flagged") boolean flagged,
            @JsonProperty("reasons") List<String> reasons,
            @JsonProperty("model_version") String modelVersion,
            @JsonProperty("alert_id") Long alertId) {
    }

    public record AlertView(
            @JsonProperty("id") long id,
            @JsonProperty("transaction_id") String transactionId,
            @JsonProperty("payment_format") String paymentFormat,
            @JsonProperty("payment_currency") String paymentCurrency,
            @JsonProperty("amount_paid") double amountPaid,
            @JsonProperty("score") double score,
            @JsonProperty("reasons") List<String> reasons,
            @JsonProperty("model_version") String modelVersion,
            @JsonProperty("status") Alert.Status status,
            @JsonProperty("review_note") String reviewNote,
            @JsonProperty("created_at") Instant createdAt,
            @JsonProperty("reviewed_at") Instant reviewedAt) {

        static AlertView of(Alert a) {
            return new AlertView(a.getId(), a.getTransactionId(), a.getPaymentFormat(),
                    a.getPaymentCurrency(), a.getAmountPaid(), a.getScore(), List.copyOf(a.getReasons()),
                    a.getModelVersion(), a.getStatus(), a.getReviewNote(), a.getCreatedAt(),
                    a.getReviewedAt());
        }
    }

    public record Review(
            @JsonProperty("status") @NotNull Alert.Status status,
            @JsonProperty("note") String note) {
    }

    @PostMapping("/payments")
    public PaymentResponse process(@Valid @RequestBody Payment payment) {
        AlertService.Outcome outcome = service.process(payment);
        ScoreResult r = outcome.result();
        return new PaymentResponse(payment.transactionId(), r.score(), r.flagged(), r.reasons(),
                r.modelVersion(), outcome.alertId());
    }

    @GetMapping("/alerts")
    public List<AlertView> list(@RequestParam(required = false) Alert.Status status) {
        return service.list(status).stream().map(AlertView::of).toList();
    }

    @GetMapping("/alerts/{id}")
    public AlertView get(@PathVariable long id) {
        return AlertView.of(service.get(id));
    }

    @PatchMapping("/alerts/{id}")
    public AlertView review(@PathVariable long id, @Valid @RequestBody Review review) {
        return AlertView.of(service.review(id, review.status(), review.note()));
    }

    // Errors become standard "problem detail" JSON with a fitting status code.

    @ExceptionHandler(ScoringClient.ScoringUnavailableException.class)
    ProblemDetail scoringDown(ScoringClient.ScoringUnavailableException e) {
        return ProblemDetail.forStatusAndDetail(HttpStatus.SERVICE_UNAVAILABLE, e.getMessage());
    }

    @ExceptionHandler(NoSuchElementException.class)
    ProblemDetail notFound(NoSuchElementException e) {
        return ProblemDetail.forStatusAndDetail(HttpStatus.NOT_FOUND, e.getMessage());
    }

    @ExceptionHandler(IllegalArgumentException.class)
    ProblemDetail badRequest(IllegalArgumentException e) {
        return ProblemDetail.forStatusAndDetail(HttpStatus.BAD_REQUEST, e.getMessage());
    }
}
