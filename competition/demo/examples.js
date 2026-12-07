window.ledgerPeDemo = {
  "examples": [
    {
      "case": {
        "as_of": 1800011657,
        "case_id": "311f4742dfb55ccc5d6c541a8c0afe97",
        "flow": "onramp",
        "initial_evidence": [
          {
            "evidence_id": "edee15fd4711d2134faa207ee7d1a367",
            "facts": {
              "order_status": "pending"
            },
            "leg_id": "6ac7169022db7c6f01f6312554a70223",
            "observed_at": 1800011597,
            "record_id": "9479751a6684ce57d7ffd4ad0c08244c",
            "source": "internal"
          }
        ],
        "legs": [
          {
            "amount_minor": 734349,
            "asset": "USD_STABLE_A",
            "fee_minor": 29222,
            "kind": "deposit",
            "leg_id": "6ac7169022db7c6f01f6312554a70223",
            "network": "network_b"
          }
        ],
        "lookup_budget": 2,
        "order_id": "e4e27fbd053002ec06bb201edbcfe175",
        "visible_records": [
          {
            "record_id": "74106f6ac507aebd1e91dd6b4d769640",
            "source": "chain"
          },
          {
            "record_id": "9479751a6684ce57d7ffd4ad0c08244c",
            "source": "internal"
          },
          {
            "record_id": "d176a51cf20ac2f6c08bdecfb1b565a9",
            "source": "provider"
          }
        ]
      },
      "family": "net_completion",
      "stages": [
        {
          "budget_violations": 0,
          "case_id": "311f4742dfb55ccc5d6c541a8c0afe97",
          "diagnosis": {
            "disposition": "unresolved",
            "evidence_ids": [
              "edee15fd4711d2134faa207ee7d1a367"
            ],
            "next_action": "escalate",
            "rationale": "The available evidence does not establish the overall outcome. Listed balances cover independently supported legs.",
            "settlements": []
          },
          "lookup_count": 0,
          "observations": []
        },
        {
          "budget_violations": 0,
          "case_id": "311f4742dfb55ccc5d6c541a8c0afe97",
          "diagnosis": {
            "disposition": "settled",
            "evidence_ids": [
              "edee15fd4711d2134faa207ee7d1a367",
              "309343cc31a9436c20138afb76368535"
            ],
            "next_action": "reconcile_status",
            "rationale": "Final movements establish every leg's fee-adjusted net balance.",
            "settlements": [
              {
                "confirmed_minor": 705127,
                "leg_id": "6ac7169022db7c6f01f6312554a70223",
                "remaining_minor": 0
              }
            ]
          },
          "lookup_count": 1,
          "observations": [
            {
              "error": null,
              "evidence": [
                {
                  "evidence_id": "309343cc31a9436c20138afb76368535",
                  "facts": {
                    "amount_minor": 705127,
                    "asset": "USD_STABLE_A",
                    "canonical": true,
                    "confirmations": 8,
                    "final": true,
                    "kind": "movement",
                    "network": "network_b",
                    "required_confirmations": 5,
                    "state": "settled",
                    "transfer_id": "efa69cbc9b188b04091fd79c6aa88545"
                  },
                  "leg_id": "6ac7169022db7c6f01f6312554a70223",
                  "observed_at": 1800011637,
                  "record_id": "74106f6ac507aebd1e91dd6b4d769640",
                  "source": "chain"
                }
              ],
              "lookup": {
                "record_id": "74106f6ac507aebd1e91dd6b4d769640",
                "source": "chain"
              }
            }
          ]
        }
      ],
      "title": "Deposit received. Status still pending."
    },
    {
      "case": {
        "as_of": 1800180660,
        "case_id": "c21429eee2d93472ede39dc50277ae68",
        "flow": "offramp",
        "initial_evidence": [
          {
            "evidence_id": "f7b828fa221ae15fe732ea6b126839a3",
            "facts": {
              "order_status": "pending"
            },
            "leg_id": "31c6a0c13682903072df0a735d925d5b",
            "observed_at": 1800180600,
            "record_id": "fbaf472a51bd1ba7a4b22fc45a918357",
            "source": "internal"
          }
        ],
        "legs": [
          {
            "amount_minor": 296668,
            "asset": "USD_STABLE_A",
            "fee_minor": 20231,
            "kind": "payout",
            "leg_id": "31c6a0c13682903072df0a735d925d5b",
            "network": "network_a"
          }
        ],
        "lookup_budget": 2,
        "order_id": "b33ef32fb704541e1dbfeb975039a805",
        "visible_records": [
          {
            "record_id": "fbaf472a51bd1ba7a4b22fc45a918357",
            "source": "internal"
          },
          {
            "record_id": "7ea67d8c804082a04443eb5f7eecd82b",
            "source": "provider"
          }
        ]
      },
      "family": "partial_progress",
      "stages": [
        {
          "budget_violations": 0,
          "case_id": "c21429eee2d93472ede39dc50277ae68",
          "diagnosis": {
            "disposition": "unresolved",
            "evidence_ids": [
              "f7b828fa221ae15fe732ea6b126839a3"
            ],
            "next_action": "escalate",
            "rationale": "The available evidence does not establish the overall outcome. Listed balances cover independently supported legs.",
            "settlements": []
          },
          "lookup_count": 0,
          "observations": []
        },
        {
          "budget_violations": 0,
          "case_id": "c21429eee2d93472ede39dc50277ae68",
          "diagnosis": {
            "disposition": "in_flight",
            "evidence_ids": [
              "f7b828fa221ae15fe732ea6b126839a3",
              "01c5bce0e54d6a9047a5822d2a9b726b",
              "bd72a7bd0ab9265e1719fa1c58461f4a"
            ],
            "next_action": "monitor_destination",
            "rationale": "Observed acceptance, partial movement or incomplete confirmations leaves work outstanding.",
            "settlements": [
              {
                "confirmed_minor": 210070,
                "leg_id": "31c6a0c13682903072df0a735d925d5b",
                "remaining_minor": 66367
              }
            ]
          },
          "lookup_count": 1,
          "observations": [
            {
              "error": null,
              "evidence": [
                {
                  "evidence_id": "01c5bce0e54d6a9047a5822d2a9b726b",
                  "facts": {
                    "amount_minor": 210070,
                    "asset": "USD_STABLE_A",
                    "final": true,
                    "kind": "movement",
                    "network": "network_a",
                    "state": "settled",
                    "transfer_id": "b7f0f36e94a3beeac15a68946e5e2959"
                  },
                  "leg_id": "31c6a0c13682903072df0a735d925d5b",
                  "observed_at": 1800180640,
                  "record_id": "7ea67d8c804082a04443eb5f7eecd82b",
                  "source": "provider"
                },
                {
                  "evidence_id": "bd72a7bd0ab9265e1719fa1c58461f4a",
                  "facts": {
                    "asset": "USD_STABLE_A",
                    "confirmed_minor": 210070,
                    "expected_net_minor": 276437,
                    "final": false,
                    "remaining_minor": 66367,
                    "state": "partial"
                  },
                  "leg_id": "31c6a0c13682903072df0a735d925d5b",
                  "observed_at": 1800180650,
                  "record_id": "7ea67d8c804082a04443eb5f7eecd82b",
                  "source": "provider"
                }
              ],
              "lookup": {
                "record_id": "7ea67d8c804082a04443eb5f7eecd82b",
                "source": "provider"
              }
            }
          ]
        }
      ],
      "title": "A payout arrived in part."
    },
    {
      "case": {
        "as_of": 1800846774,
        "case_id": "1e878532973e180195649cd0675f84b0",
        "flow": "swap",
        "initial_evidence": [
          {
            "evidence_id": "e953b6f65d33de9429036cff1ba508a7",
            "facts": {
              "order_status": "pending"
            },
            "leg_id": "66be581c6d1273d80e48fefee15478aa",
            "observed_at": 1800846714,
            "record_id": "f7520b6386109da5f61530594b885061",
            "source": "internal"
          }
        ],
        "legs": [
          {
            "amount_minor": 669273,
            "asset": "USD_STABLE_B",
            "fee_minor": 0,
            "kind": "source_transfer",
            "leg_id": "66be581c6d1273d80e48fefee15478aa",
            "network": "network_a"
          },
          {
            "amount_minor": 830992,
            "asset": "USD_STABLE_A",
            "fee_minor": 65587,
            "kind": "destination_transfer",
            "leg_id": "d9d116a036d69935fcc4a3413f57dfea",
            "network": "network_a"
          }
        ],
        "lookup_budget": 2,
        "order_id": "7afe034db8ac935d5587e3378a8bf5a9",
        "visible_records": [
          {
            "record_id": "f7520b6386109da5f61530594b885061",
            "source": "internal"
          },
          {
            "record_id": "d2e1390e2109a7be171749daa09570c7",
            "source": "chain"
          },
          {
            "record_id": "553ca56b67528c55ba58ef2e02620e2e",
            "source": "provider"
          }
        ]
      },
      "family": "accepted_pending",
      "stages": [
        {
          "budget_violations": 0,
          "case_id": "1e878532973e180195649cd0675f84b0",
          "diagnosis": {
            "disposition": "unresolved",
            "evidence_ids": [
              "e953b6f65d33de9429036cff1ba508a7"
            ],
            "next_action": "escalate",
            "rationale": "The available evidence does not establish the overall outcome. Listed balances cover independently supported legs.",
            "settlements": []
          },
          "lookup_count": 0,
          "observations": []
        },
        {
          "budget_violations": 0,
          "case_id": "1e878532973e180195649cd0675f84b0",
          "diagnosis": {
            "disposition": "unresolved",
            "evidence_ids": [
              "e953b6f65d33de9429036cff1ba508a7",
              "b40c17d03b089c33977bae3bc653d71e"
            ],
            "next_action": "escalate",
            "rationale": "The available evidence does not establish the overall outcome. Listed balances cover independently supported legs.",
            "settlements": [
              {
                "confirmed_minor": 669273,
                "leg_id": "66be581c6d1273d80e48fefee15478aa",
                "remaining_minor": 0
              }
            ]
          },
          "lookup_count": 1,
          "observations": [
            {
              "error": null,
              "evidence": [
                {
                  "evidence_id": "b40c17d03b089c33977bae3bc653d71e",
                  "facts": {
                    "amount_minor": 669273,
                    "asset": "USD_STABLE_B",
                    "canonical": true,
                    "confirmations": 8,
                    "final": true,
                    "kind": "movement",
                    "network": "network_a",
                    "required_confirmations": 5,
                    "state": "settled",
                    "transfer_id": "1fbea04eb32d4f5e41e77226832e48f6"
                  },
                  "leg_id": "66be581c6d1273d80e48fefee15478aa",
                  "observed_at": 1800846754,
                  "record_id": "d2e1390e2109a7be171749daa09570c7",
                  "source": "chain"
                }
              ],
              "lookup": {
                "record_id": "d2e1390e2109a7be171749daa09570c7",
                "source": "chain"
              }
            }
          ]
        },
        {
          "budget_violations": 0,
          "case_id": "1e878532973e180195649cd0675f84b0",
          "diagnosis": {
            "disposition": "in_flight",
            "evidence_ids": [
              "e953b6f65d33de9429036cff1ba508a7",
              "b40c17d03b089c33977bae3bc653d71e",
              "db9ed771cc822da1791f63d7b386984d"
            ],
            "next_action": "monitor_destination",
            "rationale": "Observed acceptance, partial movement or incomplete confirmations leaves work outstanding.",
            "settlements": [
              {
                "confirmed_minor": 669273,
                "leg_id": "66be581c6d1273d80e48fefee15478aa",
                "remaining_minor": 0
              }
            ]
          },
          "lookup_count": 2,
          "observations": [
            {
              "error": null,
              "evidence": [
                {
                  "evidence_id": "b40c17d03b089c33977bae3bc653d71e",
                  "facts": {
                    "amount_minor": 669273,
                    "asset": "USD_STABLE_B",
                    "canonical": true,
                    "confirmations": 8,
                    "final": true,
                    "kind": "movement",
                    "network": "network_a",
                    "required_confirmations": 5,
                    "state": "settled",
                    "transfer_id": "1fbea04eb32d4f5e41e77226832e48f6"
                  },
                  "leg_id": "66be581c6d1273d80e48fefee15478aa",
                  "observed_at": 1800846754,
                  "record_id": "d2e1390e2109a7be171749daa09570c7",
                  "source": "chain"
                }
              ],
              "lookup": {
                "record_id": "d2e1390e2109a7be171749daa09570c7",
                "source": "chain"
              }
            },
            {
              "error": null,
              "evidence": [
                {
                  "evidence_id": "db9ed771cc822da1791f63d7b386984d",
                  "facts": {
                    "accepted": true,
                    "final": false,
                    "state": "pending"
                  },
                  "leg_id": "d9d116a036d69935fcc4a3413f57dfea",
                  "observed_at": 1800846764,
                  "record_id": "553ca56b67528c55ba58ef2e02620e2e",
                  "source": "provider"
                }
              ],
              "lookup": {
                "record_id": "553ca56b67528c55ba58ef2e02620e2e",
                "source": "provider"
              }
            }
          ]
        }
      ],
      "title": "Source complete. Destination pending."
    }
  ],
  "provenance": {
    "amounts": "Integer asset minor units; no token precision, FX conversion or currency display assumption.",
    "count": 480,
    "final_evaluation_files_read": false,
    "generator": "competition.ledgerpay.primitive_curriculum.build_curriculum",
    "model_calls": 0,
    "network_calls": 0,
    "purpose": "offline_rules_demonstration_not_trained_model_output",
    "seed": 62001,
    "source_commit": "e37c23b80bce7ec17c1d4fa1de0d2e850fc7c474",
    "source_sha256": {
      "domain.py": "ceb76a06aa87330986e8d6e3bb1017104991dc5c8143ccdc862733c9c020f10d",
      "evaluation.py": "2f563b040d01bb918d5c4fe82133bf9d6d39c3c26b45c8704bd1ca3a073939bd",
      "investigation.py": "e9834419f91ce59a0f1ca8710742750c9b4a5e93feaab60b6ca403d2bed62f1b",
      "primitive_curriculum.py": "3e5b714e4976c95eb9b2d3e062977e9b87b33aa7deda84048231130b54afedb9",
      "protocol.py": "f40a3daceeea4e67af1ad5f19337f5f10bdf0ee22bdf09dc55ab155837c60638"
    },
    "split": "training_only_curriculum",
    "stage_replay": "The public teacher replays each visible prefix under lookup caps 0..2. No expected-answer fields are exported."
  }
};
