package com.riskplatform.alerts;

import java.util.List;
import java.util.NoSuchElementException;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

/** The business rules: score each payment, keep an alert for the flagged ones. */
@Service
public class AlertService {

    private final ScoringClient scoring;
    private final AlertRepository alerts;

    public AlertService(ScoringClient scoring, AlertRepository alerts) {
        this.scoring = scoring;
        this.alerts = alerts;
    }

    /** What happened to one payment: its score, and the alert id if it was flagged. */
    public record Outcome(ScoreResult result, Long alertId) {
    }

    @Transactional
    public Outcome process(Payment payment) {
        ScoreResult result = scoring.score(payment);
        if (!result.flagged()) {
            return new Outcome(result, null);
        }
        // Sending the same payment twice returns the existing alert instead of a duplicate.
        Alert alert = alerts.findByTransactionId(payment.transactionId())
                .orElseGet(() -> alerts.save(new Alert(payment, result)));
        return new Outcome(result, alert.getId());
    }

    @Transactional(readOnly = true)
    public List<Alert> list(Alert.Status status) {
        return status == null
                ? alerts.findAllByOrderByScoreDesc()
                : alerts.findByStatusOrderByScoreDesc(status);
    }

    @Transactional(readOnly = true)
    public Alert get(long id) {
        return alerts.findById(id).orElseThrow(() -> new NoSuchElementException("no alert " + id));
    }

    @Transactional
    public Alert review(long id, Alert.Status status, String note) {
        Alert alert = get(id);
        alert.review(status, note);
        return alert;
    }
}
