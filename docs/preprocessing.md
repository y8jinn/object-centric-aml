# Data and observation scope

Set data, workspace and output paths in config/runtime.json before initializing the workspace. Use the original byte order, header and filenames. Each of HI-Small, HI-Medium and LI-Small requires the suffixes _Trans.csv, _accounts.csv and _Patterns.txt. Do not sort or re-export the source CSV. The recorded line number starts at two and identifies a physical event. It carries no within-minute ordering information.

All windows start on 1 September 2022 at 00:00. September 1 supplies initial history and received-currency median calibration. Targets start on September 2 at 00:00. Exclusive ends are September 18 at 16:19 for HI-Small, September 28 at 15:59 for HI-Medium and September 17 at 15:29 for LI-Small. Source timezone is unspecified.

The account key joins the normalized bank ID to the string account number. An Entity represents the documented holder. The TransferEvent has sender and receiver relationships to accounts, including two roles for a self-transfer. Keep paid and received amounts and their currencies separate. See phase1_data_preparation/account_event_ocel.py for event_from_record, edge_from_event and write_objects. The high-incidence small projection contains a label for a separate truth export. Feature queries select only unlabeled attributes.

A fan-in receiver has at least three distinct non-self senders over the target period. Three-account directed cycles define cycle eligibility. Multiple physical transfers may support one structural link. Account-level pattern positives are the focal receivers of verified complete FAN-IN attempts or participants in verified complete CYCLE attempts. An indeterminate pattern target is excluded from that comparison. A documented nonparticipant can be involved in other labeled activity. The overall target is direct participation on either side of a positive transfer. No propagation through ownership is used.

The instructions in protocol encode the operational investigation guidance. Third-party guidance documents and third-party source trees are excluded. No separate retrieval service is required to inspect the stored instructions.
