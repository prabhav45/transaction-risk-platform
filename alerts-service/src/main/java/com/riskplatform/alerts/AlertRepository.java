package com.riskplatform.alerts;

import java.util.List;
import java.util.Optional;
import org.springframework.data.jpa.repository.JpaRepository;

/** Spring writes the SQL for these from the method names. */
public interface AlertRepository extends JpaRepository<Alert, Long> {

    Optional<Alert> findByTransactionId(String transactionId);

    List<Alert> findAllByOrderByScoreDesc();

    List<Alert> findByStatusOrderByScoreDesc(Alert.Status status);
}
