package com.riskplatform.alerts;

import jakarta.persistence.Column;
import jakarta.persistence.ElementCollection;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.FetchType;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.Id;
import jakarta.persistence.OrderColumn;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;

/** A flagged payment waiting for, or after, an analyst's review. One row per payment. */
@Entity
public class Alert {

    public enum Status { OPEN, CONFIRMED, DISMISSED }

    @Id
    @GeneratedValue
    private Long id;

    @Column(nullable = false, unique = true)   // the same payment never makes two alerts
    private String transactionId;

    private String paymentFormat;
    private String paymentCurrency;
    private double amountPaid;
    private double score;
    private String modelVersion;

    @ElementCollection(fetch = FetchType.EAGER)
    @OrderColumn
    private List<String> reasons = new ArrayList<>();

    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private Status status = Status.OPEN;

    private String reviewNote;
    private Instant createdAt = Instant.now();
    private Instant reviewedAt;

    protected Alert() {
        // for JPA
    }

    public Alert(Payment payment, ScoreResult result) {
        this.transactionId = payment.transactionId();
        this.paymentFormat = payment.paymentFormat();
        this.paymentCurrency = payment.paymentCurrency();
        this.amountPaid = payment.amountPaid();
        this.score = result.score();
        this.modelVersion = result.modelVersion();
        this.reasons = new ArrayList<>(result.reasons());
    }

    public void review(Status newStatus, String note) {
        if (newStatus == Status.OPEN) {
            throw new IllegalArgumentException("a review must set CONFIRMED or DISMISSED");
        }
        this.status = newStatus;
        this.reviewNote = note;
        this.reviewedAt = Instant.now();
    }

    public Long getId() { return id; }
    public String getTransactionId() { return transactionId; }
    public String getPaymentFormat() { return paymentFormat; }
    public String getPaymentCurrency() { return paymentCurrency; }
    public double getAmountPaid() { return amountPaid; }
    public double getScore() { return score; }
    public String getModelVersion() { return modelVersion; }
    public List<String> getReasons() { return reasons; }
    public Status getStatus() { return status; }
    public String getReviewNote() { return reviewNote; }
    public Instant getCreatedAt() { return createdAt; }
    public Instant getReviewedAt() { return reviewedAt; }
}
