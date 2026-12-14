/*
* Copyright © Advanced Micro Devices, Inc., or its affiliates.
*
* SPDX-License-Identifier: MIT
*/
#ifndef ROCRTST_SUITES_FUNCTIONAL_QUEUE_ERROR_RECOVERY_H_
#define ROCRTST_SUITES_FUNCTIONAL_QUEUE_ERROR_RECOVERY_H_

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "suites/test_common/test_base.h"

enum RecoveryErrorType {
  RECOVERY_INVALID_DIMENSION,
  RECOVERY_INVALID_GROUP_MEMORY,
  RECOVERY_INVALID_KERNEL_OBJECT,
  RECOVERY_INVALID_PACKET_FORMAT,
  RECOVERY_TRAP_ABORT
};

class QueueErrorRecoveryTest : public TestBase {
 public:
  QueueErrorRecoveryTest();
  virtual ~QueueErrorRecoveryTest();

  virtual void SetUp();
  virtual void Run();
  virtual void Close();
  virtual void DisplayResults() const;
  virtual void DisplayTestInfo(void);

  void TestRecoveryInvalidDimension(void);
  void TestRecoveryInvalidGroupMemory(void);
  void TestRecoveryInvalidKernelObject(void);
  void TestRecoveryInvalidPacketFormat(void);
  void TestRecoveryTrapAbort(void);

  void TestMultiQueueParallelErrors(void);
  void TestInterleavedGoodBadDispatches(void);
  void TestCrossAgentRecovery(void);
  void TestExtendedRecoveryCycles(void);

 private:
  void RunRecoveryCycles(hsa_agent_t cpu, hsa_agent_t gpu,
                         RecoveryErrorType error_type,
                         hsa_status_t expected_status,
                         int num_cycles);
  void RunOnAllGPUs(RecoveryErrorType error_type,
                    hsa_status_t expected_status);
  bool DispatchGoodKernel(hsa_agent_t gpu, hsa_queue_t* queue,
                          hsa_amd_memory_pool_t kernarg_pool,
                          uint64_t kernel_obj);
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_QUEUE_ERROR_RECOVERY_H_
